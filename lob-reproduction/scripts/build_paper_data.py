"""Resume-safe monthly exact event queries and memory-bounded 100 ms features."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from scripts.extract_backtest_lob import discover_pairs
from src.paper_data import build_event_day
from src.streaming_pipeline import peak_working_set_mb


def write_manifest(frame, path):
    text = frame.to_csv(index=False, lineterminator="\n")
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return  # Preserve fingerprints of unchanged manifests on resume.
    path.write_text(text, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT.parent / "backtest_data_NEW")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--symbol", type=str)
    args = parser.parse_args()
    started = time.perf_counter()
    pairs, audit = discover_pairs(args.input)
    baseline = pd.read_csv(ROOT / "data/raw/backtest_lob_20_month_input_audit.csv")
    expected = set(baseline.loc[baseline.status.eq("paired"), "relative_trade"])
    actual = {t.relative_to(args.input / "trades").as_posix() for _, t in pairs}
    if actual != expected:
        raise ValueError("Source stock/day panel changed; audit before proceeding")
    if args.symbol:
        pairs = [(o, t) for o, t in pairs if args.symbol in t.name]
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        raise ValueError("No stock/days selected")
    output = ROOT / "outputs/paper_figures/plot_data/events"
    features = ROOT / "data/processed/monthly_time_100ms_variables"
    rows = []
    for i, (order, trade) in enumerate(pairs, start=1):
        row = build_event_day(order, trade, ROOT, output, features)
        rows.append(row)
        peak = peak_working_set_mb()
        print(f"events {i}/{len(pairs)} {row['symbol']} {row['date']}: "
              f"100ms={row['rows']:,}, trades={row['continuous_trades']:,}, peak={peak:.0f} MiB", flush=True)
        if peak is not None and peak > 1024:
            raise MemoryError("Peak working set exceeded 1 GiB; completed days are reusable; reduce memory before resuming")
    frame = pd.DataFrame(rows).sort_values(["symbol", "date"])
    complete = len(rows) == len(expected)
    name = "manifest.csv" if complete else "manifest_partial.csv"
    write_manifest(frame[["symbol", "date", "path", "rows"]], features / name)
    write_manifest(frame.drop(columns=["artifacts"]), output / name)
    summary = {"stock_days": len(rows), "complete_month": complete,
               "time_rows": int(frame.rows.sum()), "continuous_trades": int(frame.continuous_trades.sum()),
               "elapsed_seconds": time.perf_counter() - started, "peak_working_set_mb": peak_working_set_mb()}
    (output / ("run_summary.json" if complete else "run_summary_partial.json")).write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
