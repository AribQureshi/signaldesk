"""Walk-forward backtest of slowdown warnings.

Question asked at the end of each decision month t:
    "Will industrial growth HORIZON_MONTHS from now be below its recent norm?"

Outcome definition
    g(m)   = 3-month average of IIP year-on-year growth for reference month m
    low(m) = g(m) < median of g over the previous MEDIAN_WINDOW months
    label(t) = low(t + HORIZON_MONTHS)

Leakage controls
    * Features are point-in-time (see transform.point_in_time).
    * A training row t' is usable at decision month t only once its outcome
      was published: release_date(IIP, t' + h) <= end of month t.
    * Thresholds and model weights are fitted on that training set only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .periods import month_end, month_range, release_date, shift
from .transform import point_in_time

FEATURE_CANDIDATES = ["cdi", "inflation_pressure", "credit_impulse"]
CLASSIFIERS = ["rule_cdi", "logistic", "gbm", "naive_momentum"]
EPISODE_MIN_MONTHS = 2
EPISODE_LOOKBACK = 3  # a warning counts for an episode up to h + 3 months before it starts


@dataclass
class BacktestResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    features: list[str]
    frame: pd.DataFrame = field(repr=False)


# ---------------------------------------------------------------- outcomes

def growth_series(clean_df: pd.DataFrame, smooth: int = config.SMOOTH_MONTHS) -> pd.Series:
    iip = clean_df[clean_df["indicator"] == config.TARGET].set_index("period")["yoy"].sort_index()
    return iip.rolling(smooth, min_periods=smooth).mean()


def low_growth(g: pd.Series, window: int = config.MEDIAN_WINDOW) -> pd.Series:
    med = g.shift(1).rolling(window, min_periods=window).median()
    return (g < med).where(g.notna() & med.notna()).astype("float")


# ---------------------------------------------------------------- frame

def build_frame(clean_df: pd.DataFrame, signals_wide: pd.DataFrame,
                horizon: int = config.HORIZON_MONTHS) -> pd.DataFrame:
    """One row per decision month: features, label, and when the label became known."""
    g = growth_series(clean_df)
    low = low_growth(g)
    lag = config.INDICATORS[config.TARGET].release_lag_days

    # Momentum baseline input: latest smoothed IIP growth that was public at t
    g_clean = clean_df[clean_df["indicator"] == config.TARGET].copy()
    g_clean["g"] = g_clean["period"].map(g)
    g_clean["low"] = g_clean["period"].map(low)
    as_of = list(signals_wide.index)
    pit_g = point_in_time(g_clean.dropna(subset=["g"]), as_of, column="g")
    pit_low = point_in_time(g_clean.dropna(subset=["low"]), as_of, column="low")

    df = signals_wide.copy()
    df["cdi_prev"] = df["cdi"].shift(1) if "cdi" in df else np.nan
    df["target_period"] = [shift(t, horizon) for t in df.index]
    df["label"] = df["target_period"].map(low)
    df["target_growth"] = df["target_period"].map(g)
    df["label_known"] = [release_date(p, lag) for p in df["target_period"]]
    df["g_known"] = pit_g.get(config.TARGET, pd.Series(index=as_of, dtype=float)).reindex(df.index)
    df["low_known"] = pit_low.get(config.TARGET, pd.Series(index=as_of, dtype=float)).reindex(df.index)
    return df


def choose_features(df: pd.DataFrame, min_coverage: float = 0.8) -> list[str]:
    base = df["cdi"].notna() if "cdi" in df else pd.Series(False, index=df.index)
    feats = []
    for c in FEATURE_CANDIDATES:
        if c in df and base.any() and df.loc[base, c].notna().mean() >= min_coverage:
            feats.append(c)
    return feats


def in_covid(p: str) -> bool:
    return config.COVID_START <= p <= config.COVID_END


# ---------------------------------------------------------------- rule

def fit_rule_threshold(s: pd.Series, y: pd.Series) -> float:
    """Pick theta maximising balanced accuracy of 'warn if s < theta' on training data."""
    best_theta, best_score = float(s.median()), -1.0
    for q in np.linspace(0.05, 0.95, 19):
        theta = float(s.quantile(q))
        warn = s < theta
        tpr = (warn & (y == 1)).sum() / max((y == 1).sum(), 1)
        tnr = (~warn & (y == 0)).sum() / max((y == 0).sum(), 1)
        score = (tpr + tnr) / 2
        if score > best_score:
            best_theta, best_score = theta, score
    return best_theta


def rule_score(df: pd.DataFrame) -> pd.Series:
    """Two-month persistence: warn only if CDI is below theta this month AND last month."""
    return df[["cdi", "cdi_prev"]].max(axis=1, skipna=False)


# ---------------------------------------------------------------- walk-forward

def walk_forward(df: pd.DataFrame, features: list[str], exclude_covid: bool = False,
                 min_train: int = config.MIN_TRAIN_MONTHS) -> pd.DataFrame:
    df = df.copy()
    df["rule_s"] = rule_score(df) if "cdi" in df else np.nan
    usable = df.dropna(subset=["label", *features, "rule_s"])
    if exclude_covid:
        usable = usable[[not (in_covid(t) or in_covid(tp)) for t, tp in zip(usable.index, usable["target_period"])]]

    preds = []
    for t in usable.index:
        cutoff = month_end(t).strftime("%Y-%m-%d")
        train = usable[(usable["label_known"] <= cutoff) & (usable.index < t)]
        if len(train) < min_train or train["label"].nunique() < 2:
            continue
        row = usable.loc[[t]]
        y = train["label"].astype(int)
        actual = int(row["label"].iloc[0])

        theta = fit_rule_threshold(train["rule_s"], y)
        s = float(row["rule_s"].iloc[0])
        preds.append(("rule_cdi", t, -s, int(s < theta), actual))

        X, x = train[features].values, row[features].values
        logit = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
        p = float(logit.fit(X, y).predict_proba(x)[0, 1])
        preds.append(("logistic", t, p, int(p >= 0.5), actual))

        gbm = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=0)
        p = float(gbm.fit(X, y).predict_proba(x)[0, 1])
        preds.append(("gbm", t, p, int(p >= 0.5), actual))

        lk = row["low_known"].iloc[0]
        if pd.notna(lk):
            preds.append(("naive_momentum", t, float(lk), int(lk == 1), actual))

        # Regression view: predicted growth vs the naive "growth stays where it is"
        reg = make_pipeline(StandardScaler(), LinearRegression())
        reg_train = train.dropna(subset=["target_growth"])
        if len(reg_train) >= min_train and pd.notna(row["target_growth"].iloc[0]):
            pred_g = float(reg.fit(reg_train[features].values, reg_train["target_growth"].values).predict(x)[0])
            preds.append(("linear_growth", t, pred_g, -1, actual))
    out = pd.DataFrame(preds, columns=["model", "as_of", "score", "warning", "actual"])
    out["target_period"] = out["as_of"].map(df["target_period"])
    return out


# ---------------------------------------------------------------- metrics

def episodes(low: pd.Series, min_len: int = EPISODE_MIN_MONTHS) -> list[str]:
    """Start months of runs of low growth lasting at least min_len months."""
    starts: list[str] = []
    run_start, run_len, prev = None, 0, None

    def close() -> None:
        if run_len >= min_len:
            starts.append(run_start)

    for p, v in low.dropna().sort_index().items():
        continues = v == 1 and run_len > 0 and prev is not None and shift(prev, 1) == p
        if continues:
            run_len += 1
        else:
            close()
            run_start, run_len = (p, 1) if v == 1 else (None, 0)
        prev = p
    close()
    return starts


def classification_metrics(pred: pd.DataFrame, low: pd.Series, horizon: int) -> dict[str, float]:
    w, y = pred["warning"].astype(bool), pred["actual"].astype(bool)
    pos, neg = y.sum(), (~y).sum()
    hit = (w & y).sum() / pos if pos else np.nan
    fa = (w & ~y).sum() / neg if neg else np.nan
    m = {
        "n": float(len(pred)),
        "hit_rate": hit,
        "false_alarm_rate": fa,
        "precision": (w & y).sum() / w.sum() if w.sum() else np.nan,
        "balanced_accuracy": (hit + (1 - fa)) / 2 if pos and neg else np.nan,
    }
    # Episode view: did a warning fire before each slowdown started, and how early?
    evaluated = set(pred["target_period"])
    eps = [e for e in episodes(low) if e in evaluated]
    warn_months = sorted(pred.loc[w, "as_of"])
    leads = []
    for e in eps:
        window = month_range(shift(e, -(horizon + EPISODE_LOOKBACK)), e)
        hits = [t for t in warn_months if t in window]
        if hits:
            leads.append(len(month_range(hits[0], e)) - 1)
    m["episodes_total"] = float(len(eps))
    m["episodes_caught"] = float(len(leads))
    m["mean_lead_months"] = float(np.mean(leads)) if leads else np.nan
    return m


def regression_metrics(pred: pd.DataFrame, df: pd.DataFrame) -> dict[str, float]:
    sub = pred.join(df[["target_growth", "g_known"]], on="as_of").dropna()
    if sub.empty:
        return {}
    rmse = float(np.sqrt(np.mean((sub["score"] - sub["target_growth"]) ** 2)))
    naive = float(np.sqrt(np.mean((sub["g_known"] - sub["target_growth"]) ** 2)))
    return {"n": float(len(sub)), "rmse": rmse, "naive_rmse": naive, "rmse_vs_naive": rmse / naive if naive else np.nan}


def run(clean_df: pd.DataFrame, signals_wide: pd.DataFrame,
        horizon: int = config.HORIZON_MONTHS) -> BacktestResult:
    df = build_frame(clean_df, signals_wide, horizon)
    features = choose_features(df)
    if not features:
        raise ValueError("No usable features: the CDI needs at least two indicators with history.")
    low = low_growth(growth_series(clean_df))

    all_preds, metric_rows = [], []
    for scenario, excl in (("all", False), ("ex_covid", True)):
        pred = walk_forward(df, features, exclude_covid=excl)
        pred["scenario"] = scenario
        all_preds.append(pred)
        for model, p in pred.groupby("model"):
            m = regression_metrics(p, df) if model == "linear_growth" else classification_metrics(p, low, horizon)
            metric_rows += [(scenario, model, k, v) for k, v in m.items()]
    preds = pd.concat(all_preds, ignore_index=True)
    metrics = pd.DataFrame(metric_rows, columns=["scenario", "model", "metric", "value"])
    return BacktestResult(preds, metrics, features, df)


def live_reading(result: BacktestResult) -> dict:
    """Latest decision month's rule-based warning, fitted on every label known by then."""
    df = result.frame.copy()
    df["rule_s"] = rule_score(df)
    have = df.dropna(subset=["rule_s"])
    if have.empty:
        return {}
    t = have.index[-1]
    cutoff = month_end(t).strftime("%Y-%m-%d")
    train = df.dropna(subset=["label", "rule_s"])
    train = train[(train["label_known"] <= cutoff) & (train.index < t)]
    if train["label"].nunique() < 2:
        return {}
    theta = fit_rule_threshold(train["rule_s"], train["label"].astype(int))
    s = float(have.loc[t, "rule_s"])
    return {
        "as_of": t,
        "target_period": have.loc[t, "target_period"],
        "cdi": float(have.loc[t, "cdi"]),
        "cdi_prev": float(have.loc[t, "cdi_prev"]),
        "threshold": theta,
        "warning": bool(s < theta),
    }
