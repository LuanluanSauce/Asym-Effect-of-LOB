"""Independent stock/day/hour OLS panels for Figures 7, 8 and A.1.

Figure error bands describe the cross-section of hourly estimates, not their
individual OLS errors. Monthly equation HAC remains in streaming_estimation;
Table 6 inference clusters the second-stage observations by trading date.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .chunking import read_feature_chunk
from .paper_data import clock_ms, hour_bins, input_fingerprint
from .streaming_estimation import StreamingOLS, system_blocks
from .variables import SLOPE_VARIABLES

SPECIFICATIONS = ["eq4_lagged_x", "eq5_contemporaneous_x"]
BETA_NAMES = ["beta_ask_low", "beta_ask_high", "beta_bid_low", "beta_bid_high"]
CLOCK_DIRECTORIES = {
    "tick": "monthly_variables", "time_3s": "monthly_time_3s_variables",
    "volume_20000": "monthly_volume_20000_variables", "time_100ms": "monthly_time_100ms_variables",
}


def estimate_hourly_day(data: pd.DataFrame, clock: str, min_observations=100):
    data = data.sort_values(["timestamp", "trade_seq"], kind="mergesort").reset_index(drop=True)
    bins = hour_bins(clock_ms(data.timestamp))
    rows = []
    for hour in range(4):
        sub = data.loc[bins == hour].copy().reset_index(drop=True)
        # Explicitly exclude the return entering the hour, even within a session.
        sub["return"] = sub.log_midquote.diff()
        kind, X5, Y5, runs = next(system_blocks(sub, 5))
        for spec in SPECIFICATIONS:
            X = X5.drop(columns="trade_direction_lag0") if spec == SPECIFICATIONS[0] else X5
            Y = Y5 if clock == "time_100ms" else Y5[["return"]]
            row = {"clock": clock, "symbol": str(data.symbol.iloc[0]), "date": str(data.date.iloc[0]),
                   "hour_bin": hour, "specification": spec, "raw_rows": len(sub), "nobs": len(X),
                   "valid_books": int(sub.book_valid.sum()), "parameters": X.shape[1] + 1,
                   "convexity_ask": sub.convexity_ask.mean(), "convexity_bid": sub.convexity_bid.mean(),
                   "return_nonzero": int(Y["return"].ne(0).sum()), "status": "insufficient_observations"}
            if len(X) >= min_observations:
                model = StreamingOLS(bandwidth=5)
                model.update_ols(X, Y)
                try:
                    model.solve()
                except ValueError as exc:
                    row["status"], row["failure_detail"] = "rank_deficient", str(exc)
                else:
                    row.update(status="ok", rank=model.rank, scaled_condition_number=model.condition_number)
                    for slope, name in zip(SLOPE_VARIABLES, BETA_NAMES):
                        row[name] = model.beta[model.names.index(slope + "_lag1"), model.targets.index("return")]
                    row["delta_ask"] = row["beta_ask_high"] - row["beta_ask_low"]
                    row["delta_bid"] = row["beta_bid_high"] - row["beta_bid_low"]
                    for i, name in enumerate(model.names):
                        row["return_coef::" + name] = model.beta[i, model.targets.index("return")]
                    if clock == "time_100ms":
                        for slope in SLOPE_VARIABLES:
                            j = model.targets.index(slope)
                            v = [model.beta[model.names.index(f"trade_direction_lag{k}"), j] for k in range(1, 6)]
                            row[slope + "::volume_immediate"] = v[0]
                            row[slope + "::volume_cumulative"] = sum(v)
            rows.append(row)
    return rows


def build_hourly_panel(root: Path, clock: str, output: Path):
    manifest = pd.read_csv(root / "data/processed" / CLOCK_DIRECTORIES[clock] / "manifest.csv",
                           dtype={"symbol": str, "date": str})
    import json
    from . import paper_data, streaming_estimation
    inputs = [root / e["path"] for e in manifest.to_dict("records")]
    fingerprint = input_fingerprint([Path(__file__), Path(paper_data.__file__), Path(streaming_estimation.__file__), *inputs])
    metadata_path = output / f"hourly_{clock}.json"
    panel_path = output / f"hourly_{clock}.csv"
    if panel_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("fingerprint") == fingerprint:
            print(f"hourly {clock}: reuse validated panel", flush=True)
            return pd.read_csv(panel_path)
    rows = []
    for i, entry in enumerate(manifest.to_dict("records"), start=1):
        data = read_feature_chunk(root / entry["path"])
        rows.extend(estimate_hourly_day(data, clock))
        if i % 10 == 0 or i == len(manifest):
            print(f"hourly {clock} {i}/{len(manifest)}", flush=True)
    panel = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    panel.to_csv(panel_path, index=False)
    metadata_path.write_text(json.dumps({"fingerprint": fingerprint, "clock": clock, "stock_days": len(manifest),
                                         "rows": len(panel), "min_usable_nobs": 100, "lags": 5,
                                         "return_boundary": "reset inside stock/day/hour",
                                         "specifications": SPECIFICATIONS}, indent=2), encoding="utf-8")
    return panel


def quantile_groups(values, cutpoints=None):
    """Stock-/panel-specific empirical deciles without splitting equal values.

    Repeated cutpoints are retained in the audit; empty nominal deciles remain
    gaps. Group membership therefore has the same empirical meaning across stocks.
    """
    v = np.asarray(values, dtype=float)
    if cutpoints is None:
        finite = v[np.isfinite(v)]
        if not len(finite):
            return np.zeros(len(v), dtype=int), np.full(9, np.nan)
        cutpoints = np.quantile(finite, np.arange(1, 10) / 10)
    cuts = np.asarray(cutpoints, dtype=float)
    labels = np.searchsorted(cuts, v, side="left") + 1
    labels[~np.isfinite(v)] = 0
    return labels, cuts


def convexity_effect_bins(panel: pd.DataFrame, side: str, repetitions=2000, seed=20261028):
    good = panel.loc[panel.status.eq("ok")].dropna(subset=[f"convexity_{side}", f"delta_{side}"]).copy()
    if good.empty:
        return pd.DataFrame(), pd.DataFrame()
    good["decile"], cuts = quantile_groups(good[f"convexity_{side}"])
    dates = sorted(good.date.unique())
    weights = np.random.default_rng(seed).multinomial(len(dates), np.full(len(dates), 1 / len(dates)), size=repetitions)
    output = []
    for decile in range(1, 11):
        sub = good.loc[good.decile.eq(decile)]
        bydate = sub.groupby("date")[f"delta_{side}"].agg(["sum", "count"]).reindex(dates, fill_value=0)
        denominators = weights @ bydate["count"].to_numpy()
        numerator = weights @ bydate["sum"].to_numpy()
        draws = np.divide(numerator, denominators, out=np.full(repetitions, np.nan), where=denominators > 0)
        lo, hi = (np.nanquantile(draws, [0.025, 0.975]) if sub.date.nunique() >= 2 else [np.nan, np.nan])
        output.append({"side": side, "decile": decile, "mean": sub[f"delta_{side}"].mean(),
                       "ci_low": lo, "ci_high": hi, "n": len(sub), "dates": sub.date.nunique(),
                       "bootstrap_valid_repetitions": int(np.isfinite(draws).sum()),
                       "mean_convexity": sub[f"convexity_{side}"].mean()})
    cutframe = pd.DataFrame({"side": side, "quantile": np.arange(1, 10) / 10, "cutpoint": cuts})
    return pd.DataFrame(output), cutframe


def table6_clustered(panel: pd.DataFrame):
    """OLS on first/last-hour dummies; CR1 sandwich clustered by date."""
    rows = []
    for side in ("ask", "bid"):
        good = panel.loc[panel.status.eq("ok")].dropna(subset=[f"delta_{side}"])
        if len(good) <= 3 or good.date.nunique() < 2:
            continue
        X = np.column_stack([np.ones(len(good)), good.hour_bin.eq(0), good.hour_bin.eq(3)])
        if np.linalg.matrix_rank(X) != X.shape[1]:
            continue
        y = good[f"delta_{side}"].to_numpy()
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        scores = pd.DataFrame(X * (y - X @ beta)[:, None]).groupby(good.date.to_numpy()).sum().to_numpy()
        bread = np.linalg.inv(X.T @ X)
        g, n, p = len(scores), len(X), X.shape[1]
        covariance = bread @ (scores.T @ scores) @ bread * g / (g - 1) * (n - 1) / (n - p)
        se = np.sqrt(np.maximum(np.diag(covariance), 0))
        t = np.divide(beta, se, out=np.full(p, np.nan), where=se > 0)
        for k, name in enumerate(["constant", "first_hour", "last_hour"]):
            rows.append({"side": side, "term": name, "coefficient": beta[k], "coefficient_bps": beta[k] * 10000,
                         "standard_error": se[k], "p_value": 2 * stats.t.sf(abs(t[k]), g - 1),
                         "observations": n, "date_clusters": g, "inference": "CR1_date_cluster_t_Gminus1"})
    return pd.DataFrame(rows)
