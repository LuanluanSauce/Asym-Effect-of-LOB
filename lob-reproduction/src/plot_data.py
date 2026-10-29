"""Chunked, caption-specific plot statistics; exact quantiles of small panels."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .chunking import iter_symbol_days, read_feature_chunk
from .hourly_estimation import CLOCK_DIRECTORIES, quantile_groups
from .paper_data import HOUR_WINDOWS, clock_ms, hour_bins, input_fingerprint, write_parquet_batches

MODEL_OUTPUTS = {"tick": "monthly", "time_3s": "monthly_time_3s",
                 "volume_20000": "monthly_volume_20000", "time_100ms": "monthly_time_100ms"}


def panel_summary(frame, columns, group_columns):
    rows = []
    for keys, group in frame.groupby(group_columns, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for name in columns:
            values = group[name].dropna()
            rows.append({**dict(zip(group_columns, keys)), "variable": name, "n": len(values),
                         "mean": values.mean(), "p25": values.quantile(.25),
                         "median": values.median(), "p75": values.quantile(.75)})
    return pd.DataFrame(rows)


def histogram_quantile(counter, q):
    keys = np.array(sorted(counter), dtype=float)
    counts = np.array([counter[k] for k in keys], dtype=np.int64)
    if not len(keys):
        return np.nan
    cumulative = counts.cumsum()
    position = (cumulative[-1] - 1) * q
    lo, hi = int(np.floor(position)), int(np.ceil(position))
    a = keys[np.searchsorted(cumulative, lo + 1)]
    b = keys[np.searchsorted(cumulative, hi + 1)]
    return a + (b - a) * (position - lo)


def build_descriptive_data(root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    clocks = ["tick", "time_3s", "volume_20000"]
    manifests = {c: root / "data/processed" / CLOCK_DIRECTORIES[c] / "manifest.csv" for c in clocks}
    manifest_frames = {c: pd.read_csv(p, dtype={"symbol": str, "date": str}) for c, p in manifests.items()}
    feature_inputs = [root / p for frame in manifest_frames.values() for p in frame.path]
    rawpath = root / "data/raw/backtest_lob_20_month.parquet"
    fingerprint = input_fingerprint([Path(__file__), rawpath, *manifests.values(), *feature_inputs])
    metadata_path = output / "descriptive_summary.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("fingerprint") == fingerprint and all((output / n).exists() for n in metadata["artifacts"]):
            return metadata
    hours, days, counts = [], [], []
    lookup = {}
    for clock, manifest_path in manifests.items():
        manifest = manifest_frames[clock]
        durations = {}
        for e in manifest.to_dict("records"):
            data = read_feature_chunk(root / e["path"])
            if clock == "tick":
                lookup[(e["symbol"], e["date"])] = root / e["path"]
            bins = hour_bins(clock_ms(data.timestamp))
            for hour in range(4):
                sub = data.loc[bins == hour]
                hours.append({"clock": clock, "symbol": e["symbol"], "date": e["date"], "hour_bin": hour,
                              "convexity_ask": sub.convexity_ask.mean(), "convexity_bid": sub.convexity_bid.mean(),
                              "valid_books": int(sub.book_valid.sum()), "snapshots": len(sub)})
            days.append({"clock": clock, "symbol": e["symbol"], "date": e["date"],
                         "convexity_ask": data.convexity_ask.mean(), "convexity_bid": data.convexity_bid.mean(),
                         "valid_books": int(data.book_valid.sum()), "snapshots": len(data)})
            r = data["return"].dropna()
            nz = r[r.ne(0)]
            counts.append({"clock": clock, "symbol": e["symbol"], "date": e["date"], "snapshots": len(data),
                           "valid_books": int(data.book_valid.sum()), "return_observations": len(r),
                           "zero_returns": int(r.eq(0).sum()), "nonzero_returns": len(nz),
                           "nonzero_sum": nz.sum(), "nonzero_squares": (nz * nz).sum()})
            dt = data.groupby("session").timestamp.diff().dt.total_seconds().dropna() * 1000
            values, freq = np.unique(np.rint(dt).astype(np.int64), return_counts=True)
            counter = durations.setdefault(e["symbol"], Counter())
            counter.update(dict(zip(values.tolist(), freq.tolist())))
        for symbol, counter in durations.items():
            counts.append({"clock": clock, "symbol": symbol, "date": "interval_summary",
                           "interval_median_ms": histogram_quantile(counter, .5),
                           "interval_p05_ms": histogram_quantile(counter, .05),
                           "interval_p95_ms": histogram_quantile(counter, .95),
                           "interval_mean_ms": sum(k * n for k, n in counter.items()) / sum(counter.values())})
        print(f"descriptive compact {clock}: {len(manifest)} days", flush=True)
    hour_frame = pd.DataFrame(hours)
    hour_frame.to_csv(output / "convexity_hour_panel.csv", index=False)
    day_frame = pd.DataFrame(days)
    day_frame.to_csv(output / "convexity_day_panel.csv", index=False)
    panel_summary(hour_frame, ["convexity_ask", "convexity_bid"], ["clock", "hour_bin"]).to_csv(
        output / "figure03_convexity.csv", index=False)
    count_frame = pd.DataFrame(counts)
    daily = count_frame.loc[count_frame.date.ne("interval_summary")].copy()
    daily.to_csv(output / "clock_counts_by_day.csv", index=False)
    bystock = daily.groupby(["clock", "symbol"])[["snapshots", "valid_books", "return_observations", "zero_returns",
                                                           "nonzero_returns", "nonzero_sum", "nonzero_squares"]].sum().reset_index()
    intervals = count_frame.loc[count_frame.date.eq("interval_summary"), ["clock", "symbol", "interval_median_ms",
                                                                         "interval_p05_ms", "interval_p95_ms", "interval_mean_ms"]]
    bystock = bystock.merge(intervals, on=["clock", "symbol"], validate="one_to_one")
    bystock["zero_return_rate"] = bystock.zero_returns / bystock.return_observations
    bystock["nonzero_return_std"] = np.sqrt(np.maximum(
        (bystock.nonzero_squares - bystock.nonzero_sum**2 / bystock.nonzero_returns) / (bystock.nonzero_returns - 1), 0))
    bystock.to_csv(output / "clock_statistics_by_stock.csv", index=False)

    norm = {(h, side): {"price": np.zeros(20), "quantity": np.zeros(20), "n": 0}
            for h in (0, 2, 3) for side in ("ask", "bid")}
    rawhours = []
    for i, (symbol, date_raw, raw) in enumerate(iter_symbol_days(rawpath), start=1):
        date = str(pd.Timestamp(date_raw).date())
        compact = read_feature_chunk(lookup[(symbol, date)])
        if not np.array_equal(raw.trade_seq.to_numpy(), compact.trade_seq.to_numpy()):
            raise ValueError("Raw and compact trade sequence mismatch")
        bins = hour_bins(clock_ms(raw.timestamp))
        valid = compact.book_valid.to_numpy(dtype=bool)
        mid = (raw.ask_price_1 + raw.bid_price_1).to_numpy() / 2
        spread = np.zeros(len(raw))
        spread[:] = np.nan
        weighted = {}
        for side in ("ask", "bid"):
            prices = raw[[f"{side}_price_{j}" for j in range(1, 21)]].to_numpy(dtype=float)
            qty = raw[[f"{side}_qty_{j}" for j in range(1, 21)]].to_numpy(dtype=float)
            weighted[side] = np.divide((prices * qty).sum(axis=1), qty.sum(axis=1))
            for h in (0, 2, 3):
                mask = valid & (bins == h)
                p, q, m = prices[mask], qty[mask], mid[mask]
                if not len(p):
                    continue
                normp = (p - m[:, None]) / (p[:, -1] - m)[:, None]
                if side == "bid":
                    normp *= -1
                normq = q.cumsum(axis=1) / q.sum(axis=1)[:, None]
                norm[(h, side)]["price"] += normp.sum(axis=0)
                norm[(h, side)]["quantity"] += normq.sum(axis=0)
                norm[(h, side)]["n"] += len(p)
        spread[valid] = (weighted["ask"] - weighted["bid"])[valid]
        for h in range(4):
            m = bins == h
            rawhours.append({"symbol": symbol, "date": date, "hour_bin": h,
                             "immediate_book_spread": pd.Series(spread[m]).mean(),
                             "immediate_book_valid": int(np.isfinite(spread[m]).sum())})
        if i % 20 == 0:
            print(f"descriptive full depth {i}/220", flush=True)
    shape = []
    for (h, side), values in norm.items():
        for level in range(20):
            shape.append({"hour_bin": h, "side": side, "level": level + 1, "n": values["n"],
                          "normalized_price": values["price"][level] / values["n"] if values["n"] else np.nan,
                          "normalized_quantity": values["quantity"][level] / values["n"] if values["n"] else np.nan})
    pd.DataFrame(shape).to_csv(output / "figure02_normalized_shape.csv", index=False)
    pd.DataFrame(rawhours).to_csv(output / "immediate_spread_hour_panel.csv", index=False)
    artifacts = ["convexity_hour_panel.csv", "convexity_day_panel.csv", "figure03_convexity.csv",
                 "clock_counts_by_day.csv", "clock_statistics_by_stock.csv", "figure02_normalized_shape.csv",
                 "immediate_spread_hour_panel.csv"]
    metadata = {"fingerprint": fingerprint, "artifacts": artifacts, "stock_days_per_clock": len(manifest),
                "figure02_weight": "all_valid_trade_snapshots_pooled_after_snapshot_normalization",
                "figure03_weight": "equal_stock_day_hour_means"}
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def build_event_plot_data(root: Path, output: Path):
    event_manifest = pd.read_csv(output / "events/manifest.csv", dtype={"symbol": str, "date": str})
    if len(event_manifest) != 220:
        raise ValueError("Event plots require all 220 paired stock/days")
    fingerprint = input_fingerprint([Path(__file__), output / "events/manifest.csv",
                                     output / "convexity_day_panel.csv",
                                     *[root / p for p in event_manifest.trade_path]])
    metadata_path = output / "event_plot_summary.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("fingerprint") == fingerprint and all((output / p).exists() for p in metadata["artifacts"]):
            return metadata
    hourly = []
    cutrows = []
    trade_bin_paths = []
    for symbol, entries in event_manifest.groupby("symbol", sort=True):
        frames = []
        for e in entries.to_dict("records"):
            trade = pd.read_parquet(root / e["trade_path"])
            frames.append(trade[["trade_quantity", "pre_convexity_ask", "pre_convexity_bid"]])
            for h in range(4):
                sub = trade.loc[trade.hour_bin.eq(h)]
                hourly.append({"symbol": symbol, "date": e["date"], "hour_bin": h, "transactions": len(sub),
                               "total_shares": sub.trade_quantity.sum(), "mean_trade_shares": sub.trade_quantity.mean(),
                               "turnover_cny": (sub.trade_price * sub.trade_quantity).sum(),
                               "post_book_spread": sub.post_book_spread.mean(),
                               "post_book_valid": int(sub.post_book_valid.sum()),
                               "pre_book_valid": int(sub.pre_book_valid.sum()),
                               "transactions_per_minute": len(sub) / ((HOUR_WINDOWS[h][1] - HOUR_WINDOWS[h][0]) / 60000)})
        # Only one stock's three narrow columns are concatenated, never the month of books.
        stock = pd.concat(frames, ignore_index=True)
        stock["decile"], cuts = quantile_groups(stock.trade_quantity)
        for j, value in enumerate(cuts, start=1):
            cutrows.append({"symbol": symbol, "quantile": j / 10, "cutpoint": value,
                            "actual_groups": stock.decile.nunique(), "repeated_cutpoints": len(cuts) - len(np.unique(cuts)),
                            "tie_rule": "equal_sizes_unsplit_empty_nominal_deciles_left_blank"})
        path = output / "trade_bins" / f"{symbol}.parquet"
        write_parquet_batches(stock.sort_values("decile"), path)
        trade_bin_paths.append(path)
        print(f"trade deciles {symbol}: {len(stock):,} trades, {stock.decile.nunique()} occupied groups", flush=True)
        del stock, frames
    pd.DataFrame(cutrows).to_csv(output / "figure04_cutpoints.csv", index=False)
    rows = []
    for decile in range(1, 11):
        narrow = pd.concat([pq.read_table(p, filters=[("decile", "=", decile)],
                                         columns=["pre_convexity_ask", "pre_convexity_bid"]).to_pandas()
                            for p in trade_bin_paths], ignore_index=True)
        for side in ("ask", "bid"):
            v = narrow[f"pre_convexity_{side}"].dropna()
            rows.append({"side": side, "decile": decile, "n": len(v), "p25": v.quantile(.25),
                         "median": v.median(), "p75": v.quantile(.75)})
    pd.DataFrame(rows).to_csv(output / "figure04_trade_size.csv", index=False)

    daily = pd.read_csv(output / "convexity_day_panel.csv")
    daily = daily.loc[daily.clock.eq("tick")].merge(event_manifest[["symbol", "date", "rv", "rv_intervals", "rv_minutes"]],
                                                  on=["symbol", "date"], validate="one_to_one")
    classified = []
    cuts5 = []
    for symbol, group in daily.groupby("symbol", sort=True):
        group = group.copy()
        group["decile"], cuts = quantile_groups(group.rv)
        classified.append(group)
        cuts5.extend({"symbol": symbol, "quantile": j / 10, "cutpoint": value,
                      "actual_groups": group.loc[group.decile.gt(0), "decile"].nunique()}
                     for j, value in enumerate(cuts, start=1))
    rv_panel = pd.concat(classified, ignore_index=True)
    rv_panel.to_csv(output / "figure05_stock_day_panel.csv", index=False)
    pd.DataFrame(cuts5).to_csv(output / "figure05_cutpoints.csv", index=False)
    rows = []
    for side in ("ask", "bid"):
        for decile in range(1, 11):
            sub = rv_panel.loc[rv_panel.decile.eq(decile)]
            v = sub[f"convexity_{side}"].dropna()
            rows.append({"side": side, "decile": decile, "n": len(v), "p25": v.quantile(.25),
                         "median": v.median(), "p75": v.quantile(.75), "stocks": sub.symbol.nunique(),
                         "dates": sub.date.nunique()})
    pd.DataFrame(rows).to_csv(output / "figure05_volatility.csv", index=False)
    hour_frame = pd.DataFrame(hourly)
    hour_frame.to_csv(output / "figure06_stock_day_hour_panel.csv", index=False)
    panel_summary(hour_frame, ["mean_trade_shares", "transactions", "total_shares", "turnover_cny", "post_book_spread",
                              "transactions_per_minute"], ["hour_bin"]).to_csv(output / "figure06_volume_spread.csv", index=False)
    metadata = {"fingerprint": fingerprint, "artifacts": ["figure04_cutpoints.csv", "figure04_trade_size.csv",
                "figure05_stock_day_panel.csv", "figure05_cutpoints.csv", "figure05_volatility.csv",
                "figure06_stock_day_hour_panel.csv", "figure06_volume_spread.csv"],
                "stock_days": 220, "figure04_tie_rule": "retain equal sizes; empty nominal deciles left blank",
                "rv_definition": "sum squared 5-minute log midquote returns within session; no 2-minute tail"}
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def compare_monthly_tables(root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    filenames = ["table2_effects.csv", "table3_h1.csv", "table4_h2.csv", "table5_h3.csv"]
    for name in filenames:
        tables = []
        for clock, folder in MODEL_OUTPUTS.items():
            source = root / "outputs" / folder / "tables" / name
            if source.exists():
                frame = pd.read_csv(source)
                frame.insert(0, "clock", clock)
                tables.append(frame)
                if clock == "time_100ms":
                    alias = name.replace("table2_", "tableA1_").replace("table3_", "tableA2_").replace("table4_", "tableA3_").replace("table5_", "tableA4_")
                    frame.drop(columns="clock").to_csv(source.parent / alias, index=False)
        if tables:
            pd.concat(tables, ignore_index=True).to_csv(output / ("comparison_" + name), index=False)
