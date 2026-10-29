"""Replay full monthly events, compare two clocks, then fit only the selected one."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.extract_backtest_lob import discover_pairs
from src.event_sampling import bar_schema, replay_bars
from src.streaming_estimation import system_blocks
from src.streaming_pipeline import peak_working_set_mb, run_chunked_pipeline
from src.variables import compute_variables


def return_statistics(frame: pd.DataFrame, scheme: str) -> dict:
    data = compute_variables(frame, x_kind="signed_volume")
    valid_returns = data["return"].dropna()
    book_mid = (frame["ask_price_1"] + frame["bid_price_1"]) / 2
    valid_best = (frame["bid_price_1"].gt(0)
                  & frame["ask_price_1"].gt(frame["bid_price_1"]))
    log_mid = np.log(book_mid.where(valid_best))
    all_returns = log_mid.groupby(frame["session"], sort=False).diff().dropna()
    # Window counts are diagnostic only; no regressions or p-values enter selection.
    _, _, Y, _ = next(system_blocks(data, lags=5))
    y = Y["return"]
    return {
        "scheme": scheme, "symbol": str(frame["symbol"].iloc[0]),
        "date": str(data["date"].iloc[0]), "observations": len(data),
        "valid_books": int(data["book_valid"].sum()),
        "invalid_books": int((~data["book_valid"]).sum()),
        "all_quote_return_observations": len(all_returns),
        "all_quote_zero_returns": int(all_returns.eq(0).sum()),
        "return_observations": len(valid_returns),
        "zero_returns": int(valid_returns.eq(0).sum()),
        "nonzero_returns": int(valid_returns.ne(0).sum()),
        "var_observations": len(y), "var_zero_returns": int(y.eq(0).sum()),
        "var_nonzero_returns": int(y.ne(0).sum()),
        "zero_flow_bars": int(data["trade_direction"].eq(0).sum()),
    }


def aggregate_statistics(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    counts = [c for c in frame.columns if c not in {"scheme", "symbol", "date"}]
    aggregate = frame.groupby(group_columns, sort=False)[counts].sum().reset_index()
    aggregate["zero_return_rate"] = aggregate["zero_returns"] / aggregate["return_observations"]
    aggregate["all_quote_zero_rate"] = (
        aggregate["all_quote_zero_returns"] / aggregate["all_quote_return_observations"]
    )
    aggregate["var_zero_rate"] = aggregate["var_zero_returns"] / aggregate["var_observations"]
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT.parent / "backtest_data_NEW")
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    output = ROOT / "outputs" / "resampling"
    output.mkdir(parents=True, exist_ok=True)
    pairs, audit = discover_pairs(args.input)
    audit.to_csv(output / "input_audit.csv", index=False)
    # Freeze the same stock/day panel used by the existing monthly benchmark.
    baseline_audit = pd.read_csv(ROOT / "data/raw/backtest_lob_20_month_input_audit.csv")
    baseline_keys = set(baseline_audit.loc[baseline_audit.status.eq("paired"), "relative_trade"])
    actual_keys = {t.relative_to(args.input / "trades").as_posix() for _, t in pairs}
    if actual_keys != baseline_keys:
        raise ValueError("Matched source panel differs from the monthly baseline; inspect input_audit.csv")

    paths = {name: ROOT / f"data/raw/backtest_lob_month_{name}.parquet"
             for name in ("time_3s", "volume_20000")}
    partials = {name: path.with_suffix(".parquet.partial") for name, path in paths.items()}
    if any(path.exists() for path in partials.values()):
        raise FileExistsError("A resampling .partial already exists; review the interrupted output")
    schema = bar_schema()
    writers = {name: pq.ParquetWriter(path, schema, compression="zstd")
               for name, path in partials.items()}
    statistics, replay_audits = [], []
    try:
        for number, (order, trade) in enumerate(pairs, start=1):
            frames, replay_audit = replay_bars(order, trade)
            replay_audits.append(replay_audit)
            for scheme, frame in frames.items():
                if frame.empty:
                    raise ValueError(f"No completed bars for {scheme}: {trade.name}")
                writers[scheme].write_table(pa.Table.from_pandas(
                    frame, schema=schema, preserve_index=False, safe=True
                ))
                statistics.append(return_statistics(frame, scheme))
            if number % 10 == 0 or number == len(pairs):
                print(f"full-event replay {number}/{len(pairs)} stock-days", flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    for scheme, partial in partials.items():
        partial.replace(paths[scheme])

    daily = pd.DataFrame(statistics)
    daily.to_csv(output / "comparison_by_day.csv", index=False)
    summary = aggregate_statistics(daily, ["scheme"])
    by_stock = aggregate_statistics(daily, ["scheme", "symbol"])
    summary.to_csv(output / "comparison_summary.csv", index=False)
    by_stock.to_csv(output / "comparison_by_stock.csv", index=False)
    pd.DataFrame(replay_audits).to_csv(output / "replay_audit.csv", index=False)
    ranked = summary.sort_values(
        ["zero_return_rate", "nonzero_returns"], ascending=[True, False]
    )
    winner = str(ranked.iloc[0]["scheme"])
    selection = {
        "selected": winner,
        "criterion": "lowest pooled complete-book zero-return rate; tie: most nonzero returns",
        "source": "complete Order+Trade event stream, identical 220 stock-day panel",
        "selection_uses_regression_p_values": False,
        "x": "signed volume in shares per bar, not a +/-1 trade sign",
        "time_interval": "[start,end); snapshot after all events <end, timestamp=end-1ms",
        "volume_policy": "close when >=20000 shares; no trade splitting; reset; discard per-session tail",
        "regression_specification": "paper Eq(5) timing retained with x replaced by bar signed volume",
        "replay_elapsed_seconds": time.perf_counter() - started,
        "peak_working_set_mb": peak_working_set_mb(),
    }
    (output / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(selection, ensure_ascii=False, indent=2), flush=True)

    # Preserve the tick model's configuration for reproducible comparisons.
    config_path = ROOT / "config.yaml"
    original = json.loads(config_path.read_text(encoding="utf-8"))
    previous_config = output / "previous_config.json"
    if not previous_config.exists():
        previous_config.write_text(json.dumps(original, indent=2), encoding="utf-8")
    selected_config = copy.deepcopy(original)
    selected_config["data"].update({
        "kind": "bar_snapshot", "input_path": paths[winner].relative_to(ROOT).as_posix(),
        "x_kind": "signed_volume", "sample": f"monthly_SSE_{winner}",
    })
    selected_config["pipeline"] = {
        "processed_directory": f"data/processed/monthly_{winner}_variables",
        "output_directory": f"outputs/monthly_{winner}",
    }
    selected_config["sampling"] = {
        "scheme": winner, "time_seconds": 3, "volume_threshold": 20_000,
        "source": "full_event_replay", "x": "signed_volume_shares",
    }
    selected_path = output / "selected_config.json"
    selected_path.write_text(json.dumps(selected_config, indent=2), encoding="utf-8")
    if not args.compare_only:
        run_chunked_pipeline(selected_config, ROOT)


if __name__ == "__main__":
    main()
