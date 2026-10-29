"""Audit figure/model artifacts and build a local, self-contained result index."""

import hashlib
from html import escape
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.hourly_estimation import CLOCK_DIRECTORIES, SPECIFICATIONS
from src.plot_data import MODEL_OUTPUTS
from src.paper_data import clock_ms, hour_bins
from src.streaming_estimation import StreamingOLS, system_blocks

OUTPUT = ROOT / "outputs/paper_figures"
DATA = OUTPUT / "plot_data"


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def main():
    checks = []
    index = pd.read_csv(OUTPUT / "figure_manifest.csv")
    names = {"tick": ["figure01_book_snapshots", "figure02_normalized_shape", "figure03_intraday_convexity",
                      "figure04_trade_size", "figure05_daily_volatility", "figure06_volume_spread_caption_shares",
                      "figure06_volume_spread_text_transactions", "figure07_immediate_effects", "figure08_convexity_effects"],
             "time_100ms": ["figureA1_signed_volume"]}
    for clock, figures in names.items():
        for figure in figures:
            require(((index.clock == clock) & (index.figure == figure)).any(), f"Missing {clock}/{figure}")
    for e in index.to_dict("records"):
        for field in ("png", "pdf", "csv"):
            require((ROOT / e[field]).is_file() and (ROOT / e[field]).stat().st_size > 0, f"Missing artifact: {e[field]}")
        require(hashlib.sha256((ROOT / e["csv"]).read_bytes()).hexdigest() == e["csv_sha256"], "Plot data checksum changed")
        require(len(pd.read_csv(ROOT / e["csv"])) == e["rows"], "Plot row count mismatch")
    checks.append("All 9 paper figure IDs, ambiguity/robustness versions and CSV hashes present")
    norm = pd.read_csv(DATA / "figure02_normalized_shape.csv")
    for _, sub in norm.groupby(["hour_bin", "side"]):
        require(len(sub) == 20 and np.all(np.diff(sub.normalized_quantity) > 0), "Normalized depth ordering")
        require(np.allclose(sub.normalized_quantity.iloc[-1], 1), "Normalized quantity endpoint")
        require(np.allclose(abs(sub.normalized_price.iloc[-1]), 1), "Normalized price endpoint")
        require(sub.n.nunique() == 1 and sub.n.iloc[0] > 0, "Normalized panel count")
    checks.append("Fig.2 normalization: 20 levels, monotonic depth, unit endpoints")
    for file in ("figure03_convexity.csv", "figure04_trade_size.csv", "figure05_volatility.csv"):
        frame = pd.read_csv(DATA / file)
        good = frame.n.gt(0)
        require((frame.loc[good, "p25"] <= frame.loc[good, "median"]).all()
                and (frame.loc[good, "median"] <= frame.loc[good, "p75"]).all(), "Quantile ordering: " + file)
    checks.append("Q25 <= median <= Q75; no incorrect requirement that the mean lie inside the IQR")
    monthly_summary = []
    reversal_frames = []
    for clock, folder in MODEL_OUTPUTS.items():
        directory = ROOT / "outputs" / folder
        manifest = pd.read_csv(ROOT / "data/processed" / CLOCK_DIRECTORIES[clock] / "manifest.csv")
        require(len(manifest) == 220 and not manifest.duplicated(["symbol", "date"]).any(), f"Stock/day panel {clock}")
        diagnostics = pd.read_csv(directory / "coefficients/model_diagnostics.csv")
        system = diagnostics.loc[diagnostics.equation.ne("forecast_return")]
        require(len(system) == 60 and (system["rank"] == system.parameters).all(), f"Monthly full-rank equations {clock}")
        quality = pd.read_csv(directory / "data_quality_by_day.csv")
        h1 = pd.read_csv(directory / "tables/table3_h1.csv")
        h2 = pd.read_csv(directory / "tables/table4_h2.csv")
        h3 = pd.read_csv(directory / "tables/table5_h3.csv")
        row = {"clock": clock, "stock_days": len(manifest), "stocks": manifest.symbol.nunique(),
               "observations": int(quality.snapshots.sum()), "valid_books": int(quality.valid_books.sum()),
               "return_observations": int(quality.usable_returns.sum()), "zero_returns": int(quality.zero_returns.sum()),
               "nonzero_returns": int((quality.usable_returns - quality.zero_returns).sum()),
               "zero_return_rate": float(quality.zero_returns.sum() / quality.usable_returns.sum()),
               "var_return_observations": int(system.loc[system.equation.eq("return"), "nobs"].sum())}
        for side in ("ask", "bid"):
            row["h1_" + side] = float(h1.loc[h1.side.eq(side), "rejection_rate"].iloc[0])
            row["h2_" + side] = float(h2.loc[h2.side.eq(side), "rejection_rate"].iloc[0])
            for slope in ("low", "high"):
                row["h3_" + side + "_" + slope] = float(h3.loc[h3.side.eq(side) & h3.slope.eq(slope), "rejection_rate"].iloc[0])
        monthly_summary.append(row)
        effects = pd.read_csv(directory / "coefficients/slope_effects.csv")
        effects.insert(0, "clock", clock)
        effects["lag2_5_sum"] = effects.cumulative_effect - effects.immediate_effect
        effects["opposing_later_lags"] = effects.immediate_effect * effects.lag2_5_sum < 0
        effects["cumulative_smaller_absolute"] = effects.cumulative_effect.abs() < effects.immediate_effect.abs()
        effects["cumulative_sign_flip"] = effects.cumulative_effect * effects.immediate_effect < 0
        tests = pd.read_csv(directory / "hypothesis_tests/h1_h3.csv")
        tests = tests.loc[tests.hypothesis.eq("H3")].copy()
        tests["slope_variable"] = [
            ("log_slope_ask_" if side == "ask" else "log_abs_slope_bid_") + ("1_5" if slope == "low" else "5_20")
            for side, slope in tests[["side", "slope"]].itertuples(index=False, name=None)]
        effects = effects.merge(tests[["symbol", "slope_variable", "p_value"]], left_on=["symbol", "slope"],
                                right_on=["symbol", "slope_variable"], validate="one_to_one")
        effects["h3_rejected_5pct"] = effects.p_value < .05
        reversal_frames.append(effects)
    summary = pd.DataFrame(monthly_summary)
    summary.to_csv(OUTPUT / "tables/clock_summary.csv", index=False)
    pd.concat(reversal_frames, ignore_index=True).to_csv(OUTPUT / "tables/reversal_diagnostics_by_stock.csv", index=False)
    checks.append("Four clocks: same 220 stock-days, 60 full-rank monthly equations each; H3 direction audited separately")

    for clock in CLOCK_DIRECTORIES:
        panel = pd.read_csv(DATA / f"hourly_{clock}.csv")
        require(len(panel) == 1760, f"Hourly total cells {clock}")
        good = panel.status.eq("ok")
        require((panel.loc[good, "nobs"] >= 100).all(), f"Hourly minimum observations {clock}")
        require((panel.loc[good, "rank"] == panel.loc[good, "parameters"]).all(), f"Hourly rank {clock}")
        for side in ("ask", "bid"):
            np.testing.assert_allclose(panel.loc[good, "delta_" + side],
                                       panel.loc[good, "beta_" + side + "_high"] - panel.loc[good, "beta_" + side + "_low"], atol=1e-12)
        require(panel.loc[~good, "beta_ask_low"].isna().all(), "Failed cells were filled rather than marked missing")
        require(panel.loc[panel.specification.eq(SPECIFICATIONS[0]), "return_coef::trade_direction_lag0"].isna().all(), "Eq4 contains x_t")
    checks.append("Hourly panels: >=100 usable observations, full rank, signed high-minus-low, failed cells remain missing, Eq4 excludes x_t")

    events = pd.read_csv(DATA / "events/manifest.csv")
    require(len(events) == 220 and int(events.rows.sum()) == 31_284_000, "100ms monthly grid count")
    replay = pd.read_csv(ROOT / "outputs/resampling/replay_audit.csv")
    for name in ("continuous_trades", "continuous_volume", "continuous_signed_volume"):
        require(int(events[name].sum()) == int(replay[name].sum()), "Event replay conservation vs existing replay: " + name)
    require((events.rv_intervals.between(0, 47)).all(), "RV five-minute session intervals")
    # Independent reconciliation of the new compact clock with existing 3s endpoints.
    candidates = [("SSE.STK.600000", "2026-08-17"), ("SSE.STK.600010", "2026-08-24"), ("SSE.STK.600007", "2026-09-15")]
    for symbol, date in candidates:
        new = pd.read_parquet(ROOT / "data/processed/monthly_time_100ms_variables" / symbol / (date + ".parquet"))
        old = pd.read_parquet(ROOT / "data/processed/monthly_time_3s_variables" / symbol / (date + ".parquet"))
        endpoint = new.iloc[29::30].reset_index(drop=True)
        cols = ["midquote", "convexity_ask", "convexity_bid"]
        np.testing.assert_allclose(endpoint[cols], old[cols], atol=1e-11, rtol=1e-12, equal_nan=True)
        np.testing.assert_array_equal(new.trade_direction.to_numpy().reshape(-1, 30).sum(axis=1), old.trade_direction)
        np.testing.assert_array_equal(new.trade_quantity.to_numpy().reshape(-1, 30).sum(axis=1), old.trade_quantity)
        require("same_direction_run_length" in new, "Missing causal run diagnostics")
    checks.append("100ms: 31,284,000 rows; volume/net flow conserved; three real stock-days reconcile at every 3s endpoint")
    require(not list(OUTPUT.rglob("*.partial")) and not list((ROOT / "data/processed/monthly_time_100ms_variables").rglob("*.partial")),
            "Unfinished generated chunks remain")
    independent = independent_hour_validation()
    checks.append("Real 600007 first-hour Eq4/Eq5 coefficients and segmented HAC match independent scaled batch OLS/reference")

    limitations = ["A 股方法复现，不是原文 DAX 数值复现；不以相同符号或显著性为完成条件。",
                   "五阶滞后的经济期限随 clock 改变，不能横向解释为同一期限的冲击响应。",
                   "Fig.6 的 caption 股数与正文笔数、Fig.7/8 的 Eq.4/5 差异分别保存，不声称原文歧义已消除。",
                   "Fig.5 每股仅 22 个日度样本；Fig.8 bootstrap 仅 22 个日期簇，均属探索性证据。",
                   "H3 拒绝只说明即时与累计不同；是否反向和幅度缩小另见逐股 reversal_diagnostics。",
                   "不含仓位、成交、PnL；Table 1 的市值元数据及 Tables 7–10 的经济价值实验不在本轮交付。"]
    result = {"checks_passed": checks, "monthly_clocks": monthly_summary, "figure_sets": len(index),
              "independent_hour_validation": independent,
              "limitations": limitations, "significance": "per-stock unadjusted 5% Wald chi-square; Bonferroni separately reported"}
    (OUTPUT / "audit_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    gallery(index, summary, limitations)
    print(json.dumps({"checks": len(checks), "figure_sets": len(index), "all_passed": True}, indent=2), flush=True)


def independent_hour_validation():
    symbol, date = "SSE.STK.600007", "2026-08-17"
    data = pd.read_parquet(ROOT / "data/processed/monthly_variables" / symbol / (date + ".parquet"))
    sub = data.loc[hour_bins(clock_ms(data.timestamp)) == 0].copy().reset_index(drop=True)
    sub["return"] = sub.log_midquote.diff()
    _, X5, Y, runs = next(system_blocks(sub))
    Y = Y[["return"]]
    panel = pd.read_csv(DATA / "hourly_tick.csv")
    rows = []
    for spec in SPECIFICATIONS:
        X = X5.drop(columns="trade_direction_lag0") if spec == SPECIFICATIONS[0] else X5
        model = StreamingOLS(5)
        model.update_ols(X, Y)
        model.solve()
        model.update_hac(X, Y, runs)
        result = model.results(symbol)["return"]
        a = np.column_stack([np.ones(len(X)), X])
        scale = np.sqrt((a*a).mean(axis=0))
        scaled = a / scale
        beta = np.linalg.lstsq(scaled, Y.to_numpy(), rcond=None)[0] / scale[:, None]
        score = scaled * (Y.to_numpy() - a @ beta)
        meat = score.T @ score
        for lag in range(1, 6):
            same = runs[lag:] == runs[:-lag]
            cross = score[lag:][same].T @ score[:-lag][same]
            meat += (1-lag/6) * (cross+cross.T)
        pinv = np.linalg.pinv(scaled)
        bread = pinv @ pinv.T
        covariance = (bread @ meat @ bread) / scale[:, None] / scale[None, :] * len(X)/(len(X)-a.shape[1])
        np.testing.assert_allclose(result.params, beta[:, 0], rtol=1e-7, atol=1e-10)
        relative = np.linalg.norm(result.covariance.to_numpy()-covariance) / np.linalg.norm(covariance)
        require(relative < 1e-7, "Independent real-hour HAC mismatch")
        stored = panel.loc[panel.symbol.eq(symbol) & panel.date.eq(date) & panel.hour_bin.eq(0) & panel.specification.eq(spec)].iloc[0]
        for i, name in enumerate(model.names):
            np.testing.assert_allclose(stored["return_coef::"+name], beta[i, 0], rtol=1e-7, atol=1e-10)
        rows.append({"symbol": symbol, "date": date, "hour_bin": 0, "specification": spec,
                     "nobs": len(X), "max_coefficient_absolute_error": float(np.max(np.abs(result.params.to_numpy()-beta[:, 0]))),
                     "hac_covariance_relative_error": float(relative)})
    return rows


def gallery(index, summary, limitations):
    html = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>LOB 论文复现结果</title>",
            "<style>body{font-family:system-ui,sans-serif;max-width:1250px;margin:32px auto;padding:0 20px;color:#172033}"
            "img{max-width:100%;height:auto}article{border-top:1px solid #ddd;margin:32px 0;padding-top:20px}"
            "table{border-collapse:collapse}td,th{padding:8px 12px;border:1px solid #ddd}p{line-height:1.7}"
            "small{color:#555}code{background:#f4f5f7;padding:2px 4px}</style>",
            "<h1>LOB 月度论文复现结果</h1><p>2026-08-17–2026-09-15；10 只股票，22 个交易日。逐笔主基准；3 秒/20k 稳健性；100 ms 附录。</p>"]
    display = summary[["clock", "zero_return_rate", "nonzero_returns", "h1_ask", "h1_bid", "h2_ask", "h2_bid"]].copy()
    for name in ["zero_return_rate", "h1_ask", "h1_bid", "h2_ask", "h2_bid"]:
        display[name] = display[name].map(lambda x: f"{x:.2%}")
    html.append(display.to_html(index=False, border=0))
    html.append("<p>零收益口径：完整盘口有效收益、滞后筛选前。拒绝率：10 股、逐股票未调整 5% 水平；不是保证原论文方向成立的比例。</p><ul>")
    html.extend("<li>" + escape(text) + "</li>" for text in limitations)
    html.append("</ul><p><a href='tables/clock_summary.csv'>全部 clock 统计</a> · <a href='tables/table6_hour_dummies.csv'>Table 6</a> · "
                "<a href='audit_summary.json'>完整审计</a> · <a href='figure_manifest.csv'>图注总索引</a></p>")
    for clock in ("tick", "time_3s", "volume_20000", "time_100ms"):
        html.append("<h2>" + escape(clock) + "</h2>")
        for e in index.loc[index.clock.eq(clock)].sort_values("figure").to_dict("records"):
            def relative(field):
                return (ROOT / e[field]).relative_to(OUTPUT).as_posix()
            html.append("<article><h3>" + escape(e["figure"]) + "</h3><img loading='lazy' src='" + relative("png") + "'>")
            html.append("<p>" + escape(e["caption_zh"]) + "</p><p><a href='" + relative("pdf") + "'>PDF</a> · <a href='"
                        + relative("csv") + "'>复画 CSV</a></p></article>")
    html.append("</html>")
    (OUTPUT / "gallery.html").write_text("\n".join(html), encoding="utf-8")


if __name__ == "__main__":
    main()
