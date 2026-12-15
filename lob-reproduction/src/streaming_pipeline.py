"""Stock/day feature chunks, pooled monthly VAR and chronological forecasts."""

from __future__ import annotations

import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .chunking import iter_symbol_days, read_feature_chunk, save_feature_chunk
from .data_processing import assign_trading_sessions, assert_post_trade_snapshots
from .design_matrix import build_forecast_matrix
from .estimation import save_coefficient_tables
from .hypothesis_tests import (
    effect_table, test_hypotheses, summarize_effects, summarize_hypothesis_tests,
)
from .paper_tables import export_paper_tables
from .signals import returns_to_signals
from .streaming_estimation import StreamingOLS, system_blocks
from .variables import compute_variables, validate_slope_levels


def peak_working_set_mb() -> float | None:
    if os.name != "nt":
        return None

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )
        ]
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_ulong,
    ]
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    return counters.PeakWorkingSetSize / 1024**2 if ok else None


def _inspect_keys(path: Path) -> list[tuple[str, str]]:
    parquet = pq.ParquetFile(path)
    keys = set()
    for i in range(parquet.num_row_groups):
        frame = parquet.read_row_group(i, columns=["symbol", "date"]).to_pandas()
        keys.update((str(s), str(pd.Timestamp(str(d)).date())) for s, d in (
            frame.drop_duplicates().itertuples(index=False, name=None)
        ))
    return sorted(keys)


def _forecast_block(data: pd.DataFrame, lags: int):
    X, y, metadata = build_forecast_matrix(data, lags=lags)
    # HAC continuity runs must be computed on retained ORIGINAL trade sequence.
    from .streaming_estimation import _continuous_run_ids
    return X, y.to_frame("forecast_return"), metadata, _continuous_run_ids(metadata)


def run_chunked_pipeline(config: dict, root: Path) -> dict:
    started = time.perf_counter()
    model_config = config.get("model", {})
    low_levels = validate_slope_levels(model_config.get("slope_low_levels", [1, 5]), "slope_low_levels")
    high_levels = validate_slope_levels(model_config.get("slope_high_levels", [5, 20]), "slope_high_levels")
    slope_metadata = {"slope_low_levels": list(low_levels), "slope_high_levels": list(high_levels),
                      "canonical_slope_names": "fixed low/high slots; use these endpoints, not column suffixes"}
    feature_input = config["data"]["kind"] == "feature_chunks"
    if not feature_input:
        assert_post_trade_snapshots(config["data"]["kind"])
    input_path = root / config["data"]["input_path"]
    feature_directory = root / config["pipeline"]["processed_directory"]
    output = root / config["pipeline"]["output_directory"]
    if feature_input:
        # Compact inputs do not contain levels 2..20, so never silently claim
        # to recompute alternative slopes from an old default feature cache.
        metadata_path = input_path.parent / "feature_metadata.json"
        feature_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else None
        if feature_metadata is None:
            if low_levels != (1, 5) or high_levels != (5, 20):
                raise ValueError("Alternative slopes require matching feature_metadata.json; rebuild from raw depth")
        elif any(feature_metadata.get(key) != slope_metadata[key]
                 for key in ("slope_low_levels", "slope_high_levels")):
            raise ValueError("Configured slope levels differ from precomputed feature metadata")
    for directory in (feature_directory, output / "coefficients", output / "hypothesis_tests", output / "signals"):
        directory.mkdir(parents=True, exist_ok=True)
    source_manifest = None
    if feature_input:
        source_manifest = pd.read_csv(input_path, dtype={"symbol": str, "date": str})
        if source_manifest.duplicated(["symbol", "date"]).any():
            raise ValueError("Duplicate stock/day in feature manifest")
        if source_manifest.empty:
            raise ValueError("Feature manifest is empty")
        feature_paths = {(e["symbol"], e["date"]): root / e["path"]
                         for e in source_manifest.to_dict("records")}
        if any(not p.resolve().is_relative_to(root.resolve()) for p in feature_paths.values()):
            raise ValueError("Feature input paths must stay inside the project")
        keys = sorted(map(tuple, source_manifest[["symbol", "date"]].to_numpy()))
    else:
        keys = _inspect_keys(input_path)
    dates = sorted({date for _, date in keys})
    forecast = config.get("forecast", {})
    forecasting_enabled = forecast.get("enabled", True)
    train_fraction = forecast.get("train_fraction", 0.7)
    if forecasting_enabled and not 0 < train_fraction < 1:
        raise ValueError("forecast.train_fraction must lie in (0, 1)")
    symbols = sorted({symbol for symbol, _ in keys})
    train_dates = {}
    for symbol in symbols:
        stock_dates = sorted({date for sym, date in keys if sym == symbol})
        split = int(len(stock_dates) * train_fraction)
        if forecasting_enabled and (split < 1 or split >= len(stock_dates)):
            raise ValueError("Day-based holdout requires at least two days per stock")
        train_dates[symbol] = set(stock_dates[:split])

    lags = config["model"]["var_lags"]
    bandwidth = config["model"]["newey_west_bandwidth"]
    models = {s: {k: StreamingOLS(bandwidth) for k in ("contemporaneous", "direction")} for s in symbols}
    if forecasting_enabled:
        for stock in models.values():
            stock["forecast"] = StreamingOLS(bandwidth)
    manifest, quality = [], []
    total_rows = total_valid = max_chunk_rows = 0

    # Pass 1: raw book -> compact persisted features -> QR factors.
    source = (iter_symbol_days(input_path) if not feature_input else (
        (e["symbol"], e["date"], read_feature_chunk(root / e["path"]))
        for e in source_manifest.to_dict("records")
    ))
    for number, (symbol, _, raw) in enumerate(source, start=1):
        data = raw if feature_input else compute_variables(
            assign_trading_sessions(raw, config["data"]["sessions"]),
            x_kind=config["data"].get("x_kind", "sign"),
            low_levels=low_levels, high_levels=high_levels,
        )
        del raw
        date = str(data["date"].iloc[0])
        if feature_input:
            path = feature_paths[(symbol, date)]
            if len(data) != int(source_manifest.loc[
                    source_manifest.symbol.eq(symbol) & source_manifest.date.eq(date), "rows"].iloc[0]):
                raise ValueError("Feature manifest row count mismatch")
        else:
            path = save_feature_chunk(data, feature_directory)
        manifest.append({"symbol": symbol, "date": date, "path": str(path.relative_to(root)), "rows": len(data)})
        zero_returns = int(data["return"].eq(0).sum())
        quality.append({
            "symbol": symbol, "date": date, "snapshots": len(data),
            "valid_books": int(data["book_valid"].sum()),
            "invalid_books": int((~data["book_valid"]).sum()),
            "usable_returns": int(data["return"].notna().sum()),
            "zero_returns": zero_returns,
            "first_timestamp": str(data["timestamp"].min()),
            "last_timestamp": str(data["timestamp"].max()),
        })
        total_rows += len(data)
        total_valid += int(data["book_valid"].sum())
        max_chunk_rows = max(max_chunk_rows, len(data))
        # Release the 80 raw depth columns before building design arrays.
        del data
        compact = read_feature_chunk(path)
        for kind, X, Y, _ in system_blocks(compact, lags):
            models[symbol][kind].update_ols(X, Y)
        if forecasting_enabled and date in train_dates[symbol]:
            X, Y, _, _ = _forecast_block(compact, lags)
            models[symbol]["forecast"].update_ols(X, Y)
        del compact
        if number % 10 == 0 or number == len(keys):
            print(f"features/QR {number}/{len(keys)}: {total_rows:,} snapshots", flush=True)

    manifest_frame = pd.DataFrame(manifest).sort_values(["symbol", "date"])
    manifest_frame.to_csv(feature_directory / "manifest.csv", index=False)
    if not feature_input:
        (feature_directory / "feature_metadata.json").write_text(
            json.dumps(slope_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    quality_frame = pd.DataFrame(quality)
    quality_frame.to_csv(output / "data_quality_by_day.csv", index=False)
    quality_frame.groupby("symbol", sort=False).agg(
        dates=("date", "nunique"), snapshots=("snapshots", "sum"),
        valid_books=("valid_books", "sum"), invalid_books=("invalid_books", "sum"),
        usable_returns=("usable_returns", "sum"), zero_returns=("zero_returns", "sum"),
        first_timestamp=("first_timestamp", "min"), last_timestamp=("last_timestamp", "max"),
    ).reset_index().to_csv(output / "data_quality.csv", index=False)
    for stock in models.values():
        for model in stock.values():
            model.solve()
    print("Monthly OLS QR solves complete; re-reading compact chunks for HAC", flush=True)

    # Pass 2: residuals/HAC and out-of-sample signals, bounded by one stock/day.
    forecast_metrics = {s: {"rows": 0, "sse": 0.0, "sae": 0.0, "nonzero": 0, "correct_nonzero": 0} for s in symbols}
    signal_rows = 0
    csv_partial = output / "signals" / "next_trade_signals.csv.partial"
    first_signal = True
    for number, entry in enumerate(manifest_frame.to_dict("records"), start=1):
        symbol, date = entry["symbol"], entry["date"]
        compact = read_feature_chunk(root / entry["path"])
        for kind, X, Y, runs in system_blocks(compact, lags):
            models[symbol][kind].update_hac(X, Y, runs)
        if forecasting_enabled:
            X, Y, meta, runs = _forecast_block(compact, lags)
            model = models[symbol]["forecast"]
            if date in train_dates[symbol]:
                model.update_hac(X, Y, runs)
            elif len(X):
                prediction = np.column_stack([np.ones(len(X)), X.to_numpy()]) @ model.beta[:, 0]
                actual = Y.iloc[:, 0].to_numpy()
                meta["actual_return_t_plus_1"] = actual
                meta["predicted_return_t_plus_1"] = prediction
                meta["signal"] = returns_to_signals(pd.Series(prediction), forecast["threshold"])
                meta["threshold"] = forecast["threshold"]
                meta["sample"] = "out_of_sample_day_holdout"
                signal_chunk = output / "signals" / symbol / f"{date}.parquet"
                signal_chunk.parent.mkdir(parents=True, exist_ok=True)
                meta.to_parquet(signal_chunk, index=False, compression="zstd")
                meta.to_csv(csv_partial, index=False, mode="w" if first_signal else "a", header=first_signal)
                first_signal = False
                signal_rows += len(meta)
                metric = forecast_metrics[symbol]
                difference = prediction - actual
                nonzero = actual != 0
                metric["rows"] += len(meta)
                metric["sse"] += float(difference @ difference)
                metric["sae"] += float(np.abs(difference).sum())
                metric["nonzero"] += int(nonzero.sum())
                metric["correct_nonzero"] += int((np.sign(prediction[nonzero]) == np.sign(actual[nonzero])).sum())
        if number % 10 == 0 or number == len(manifest):
            print(f"HAC/signals {number}/{len(manifest)}", flush=True)
    if forecasting_enabled and not first_signal:
        csv_partial.replace(output / "signals" / "next_trade_signals.csv")

    effects, tests, diagnostics = [], [], []
    for symbol in symbols:
        for kind, model in models[symbol].items():
            results = model.results(symbol)
            for equation, result in results.items():
                save_coefficient_tables({symbol: result}, output / "coefficients")
                result.covariance.to_csv(output / "coefficients" / f"{symbol}_{equation}_covariance.csv")
                diagnostics.append({
                    "symbol": symbol, "equation": equation, "nobs": result.nobs,
                    "parameters": len(result.params), "rank": model.rank,
                    "scaled_condition_number": model.condition_number,
                    "r_squared": result.r_squared, "hac_bandwidth": bandwidth,
                    "hac_boundary": "stock/date/session/contiguous_valid_run",
                })
                if equation == "return":
                    effects.append(effect_table(result, lags))
                    tests.append(test_hypotheses(result, lags))
    effects_frame = pd.concat(effects, ignore_index=True)
    tests_frame = pd.concat(tests, ignore_index=True)
    pd.DataFrame(diagnostics).to_csv(output / "coefficients" / "model_diagnostics.csv", index=False)
    effects_frame.to_csv(output / "coefficients" / "slope_effects.csv", index=False)
    summarize_effects(effects_frame).to_csv(output / "coefficients" / "slope_effects_summary.csv", index=False)
    tests_frame.to_csv(output / "hypothesis_tests" / "h1_h3.csv", index=False)
    summarize_hypothesis_tests(tests_frame).to_csv(output / "hypothesis_tests" / "h1_h3_summary.csv", index=False)
    export_paper_tables(effects_frame, tests_frame, output / "tables")
    if forecasting_enabled:
        metrics = []
        for symbol, metric in forecast_metrics.items():
            metrics.append({
                "symbol": symbol, "training_last_date": max(train_dates[symbol]),
                "test_first_date": min(d for s, d in keys if s == symbol and d not in train_dates[symbol]),
                "training_days": len(train_dates[symbol]), "test_rows": metric["rows"],
                "rmse": float(np.sqrt(metric["sse"] / metric["rows"])) if metric["rows"] else np.nan,
                "mae": metric["sae"] / metric["rows"] if metric["rows"] else np.nan,
                "nonzero_actual_returns": metric["nonzero"],
                "direction_accuracy_nonzero": metric["correct_nonzero"] / metric["nonzero"] if metric["nonzero"] else np.nan,
            })
        pd.DataFrame(metrics).to_csv(output / "signals" / "forecast_metrics.csv", index=False)

    summary = {
        "data_source": config["data"]["input_path"],
        "sample": config["data"].get("sample", "monthly_SSE"),
        "x_kind": config["data"].get("x_kind", "sign"),
        "sampling": config.get("sampling", {"scheme": "transaction"}),
        "snapshot_rows": total_rows, "valid_book_rows": total_valid,
        "invalid_book_rows": total_rows - total_valid, "symbols": len(symbols),
        "stock_days": len(manifest), "dates": dates, "max_chunk_rows": max_chunk_rows,
        "raw_month_loaded_at_once": False, "processed_directory": str(feature_directory.relative_to(root)),
        "signal_rows": signal_rows, "var_lags": lags, "newey_west_bandwidth": bandwidth,
        **slope_metadata,
        "feature_slope_metadata": ("verified" if feature_input and feature_metadata is not None
                                   else "legacy_defaults_assumed" if feature_input else "computed_from_raw"),
        "estimation": "per-stock pooled month, two-pass QR OLS and segmented Bartlett HAC",
        "hypothesis_distribution": "asymptotic Wald chi-square; F=W/q also reported",
        "same_direction_filter": "none; causal run length/duration recorded",
        "usable_returns": int(quality_frame["usable_returns"].sum()),
        "zero_returns": int(quality_frame["zero_returns"].sum()),
        "zero_return_rate": float(quality_frame["zero_returns"].sum() / quality_frame["usable_returns"].sum()),
        "forecast_split": "whole trading days, first floor(0.7 * days) training" if forecasting_enabled else "disabled",
        "elapsed_seconds": time.perf_counter() - started,
        "peak_working_set_mb": peak_working_set_mb(),
    }
    (output / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary
