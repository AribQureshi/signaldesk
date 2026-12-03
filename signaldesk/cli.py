"""Command line: signaldesk fetch | build | backtest | brief | all | status."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from . import backtest, brief, pipeline


def _print_metrics(result: backtest.BacktestResult) -> None:
    m = result.metrics.pivot_table(index=["scenario", "model"], columns="metric", values="value")
    cols = [c for c in ["n", "hit_rate", "false_alarm_rate", "balanced_accuracy", "episodes_caught",
                        "episodes_total", "mean_lead_months", "rmse", "naive_rmse"] if c in m.columns]
    with pd.option_context("display.width", 160, "display.float_format", "{:.2f}".format):
        print(f"Features: {', '.join(result.features)}")
        print(m[cols])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="signaldesk")
    parser.add_argument("command", choices=["fetch", "build", "backtest", "brief", "all", "status"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.command in ("fetch", "all"):
        for k, v in pipeline.fetch().items():
            print(f"fetched {k}: {v} months")
    if args.command in ("status", "fetch", "all"):
        print(pipeline.coverage().to_string(index=False))
    if args.command in ("build", "all"):
        sig = pipeline.build()
        print(f"built {sig['value'].notna().sum()} signal values")
    if args.command in ("backtest", "brief", "all"):
        result = pipeline.run_backtest()
        if result.predictions.empty:
            cdi = result.frame["cdi"].dropna() if "cdi" in result.frame else []
            print(
                f"Backtest skipped: the CDI has {len(cdi)} months of values; the walk-forward test needs "
                f"about {backtest.config.MIN_TRAIN_MONTHS + 24} months.\n"
                "Add more indicators to data/manual/ (see data/manual/README.md), then run `signaldesk all`."
            )
            return
        _print_metrics(result)
        if args.command in ("brief", "all"):
            path = brief.write(backtest.live_reading(result))
            print(f"brief written to {path}")


if __name__ == "__main__":
    main()
