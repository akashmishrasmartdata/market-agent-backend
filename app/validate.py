"""
Run the model validation from the command line (the same run as POST /v1/validation/runs), e.g.

  python -m app.validate                                   # Nifty 50, horizons 1-30, Kronos-mini + Chronos-2
  python -m app.validate --symbols RELIANCE.NS,TCS.NS --horizons 1,5 --origins 6
  python -m app.validate --heavy kronos-small,kronos-base --heavy-symbols 10 --heavy-horizons 1,5

Saves the report in the database (GET /v1/validation/runs/{id}) and, in --out, <id>.json, <id>.md and every scored
forecast in <id>.csv.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
from pathlib import Path

from . import db, validation
from .market import symbols
from .market.data import YahooMarketData
from .ml_server import MlServer


def _list(text: str) -> list:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse(argv) -> argparse.Namespace:
    a = argparse.ArgumentParser(description="Walk-forward validation of the finance models")
    a.add_argument("--symbols", default="nifty50", help="nifty50, or comma-separated Yahoo symbols")
    a.add_argument("--horizons", default=",".join(map(str, validation.DEFAULT_HORIZONS)))
    a.add_argument("--origins", type=int, default=12)
    a.add_argument("--span-years", type=float, default=3.0)
    a.add_argument("--history-years", type=int, default=10)
    a.add_argument("--models", default="kronos-mini,chronos-2")
    a.add_argument("--heavy", default="", help="slow models, run on the first --heavy-symbols only")
    a.add_argument("--heavy-symbols", type=int, default=10)
    a.add_argument("--heavy-horizons", default="1,5")
    a.add_argument("--no-direction", action="store_true")
    a.add_argument("--samples", type=int, default=8)
    a.add_argument("--cost-bps", type=float, default=10.0)
    a.add_argument("--out", default="data/validation")
    return a.parse_args(argv)


async def main(argv=None) -> str:
    args = parse(argv if argv is not None else sys.argv[1:])
    params = validation.ValidationParams(
        symbols=list(symbols.NIFTY50) if args.symbols.lower() == "nifty50" else _list(args.symbols),
        horizons=[int(x) for x in _list(args.horizons)], origins=args.origins, span_years=args.span_years,
        models=_list(args.models), heavy_models=_list(args.heavy), heavy_symbols=args.heavy_symbols,
        heavy_horizons=[int(x) for x in _list(args.heavy_horizons)], direction=not args.no_direction, samples=args.samples,
        cost_bps=args.cost_bps,
    )
    await db.init_db()
    run_id = await validation.start_run(params)
    records: list = []
    try:
        report = await validation.run(YahooMarketData(years=args.history_years), MlServer(), params, validation.progress_saver(run_id, echo=True), records)
    except Exception as exc:
        await validation.finish_run(run_id, None, f"{type(exc).__name__}: {exc}")
        raise
    await validation.finish_run(run_id, report, None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run_id}.json").write_text(json.dumps(report, indent=1, default=str))
    md = validation.summary_markdown(report)
    (out / f"{run_id}.md").write_text(md)
    if records:
        keys = ["symbol", "horizon", "model", "date", "regime", "last", "actual", "likely", "low", "high", "prob_up", "stride"]
        with open(out / f"{run_id}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(records)
    print(md)
    print(f"\nrun {run_id}: {out / (run_id + '.json')}")
    await db.dispose()
    return run_id


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(main())
