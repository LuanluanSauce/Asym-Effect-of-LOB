"""Headless paper figures, each accompanied by CSV and a caption manifest."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .hourly_estimation import BETA_NAMES, SPECIFICATIONS, convexity_effect_bins, table6_clustered
from .paper_data import HOUR_LABELS, HOUR_WINDOWS
from .variables import SLOPE_VARIABLES

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 180, "axes.grid": True,
                     "grid.alpha": .2, "pdf.fonttype": 42})
SAMPLE = "SSE: 10 stocks, 22 days (2026-08-17 to 2026-09-15)"
COLORS = ["#d97706", "#b91c1c", "#0284c7", "#1e3a8a"]


class PaperPlotter:
    def __init__(self, root: Path):
        self.root = root
        self.output = root / "outputs/paper_figures"
        self.data = self.output / "plot_data"
        self.manifests = self.output / "manifests"
        self.manifests.mkdir(parents=True, exist_ok=True)
        self.code_hashes = {name: hashlib.sha256((root / "src" / name).read_bytes()).hexdigest()
                            for name in ("plotting.py", "plot_data.py", "paper_data.py", "hourly_estimation.py")}

    def save(self, figure, name, clock, data, caption, **metadata):
        directory = self.output / clock
        directory.mkdir(parents=True, exist_ok=True)
        filename = f"{name}_{clock}"
        csvpath = self.data / (filename + ".csv")
        data.to_csv(csvpath, index=False)
        figure.tight_layout()
        figure.text(.5, -.015, "Study sample: " + SAMPLE + " | clock: " + clock,
                    ha="center", va="top", fontsize=8, color="#555555")
        for extension in ("png", "pdf"):
            figure.savefig(directory / (name + "." + extension), bbox_inches="tight")
        plt.close(figure)
        description = {"figure": name, "clock": clock, "sample": SAMPLE, "caption_zh": caption,
                       "csv": str(csvpath.relative_to(self.root)), "rows": len(data),
                       "csv_sha256": hashlib.sha256(csvpath.read_bytes()).hexdigest(),
                       "png": str((directory / (name + ".png")).relative_to(self.root)),
                       "pdf": str((directory / (name + ".pdf")).relative_to(self.root)),
                       "paper_source": "../论文复现(Asymmetric Effects of the Limit Order Book on Price Dynamics).pdf",
                       "study_config": f"configs/monthly_{clock}.yaml",
                       "raw_event_panel_audit": "data/raw/backtest_lob_20_month_input_audit.csv",
                       "plot_code_sha256": self.code_hashes,
                       "hour_windows_ms": HOUR_WINDOWS, "hour_labels": HOUR_LABELS,
                       "invalid_depth": "skip incomplete/invalid 20-level books; no imputation",
                       "same_direction_filter": "none", **metadata}
        (self.manifests / (filename + ".json")).write_text(
            json.dumps(description, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"figure {clock}/{name}: PNG + PDF + CSV + caption", flush=True)

    @staticmethod
    def hour_axis(ax):
        ax.set_xticks(range(4), HOUR_LABELS, rotation=25, ha="right")
        ax.set_xlabel("Continuous trading window (third window: 57 min)")

    def figure01(self):
        path = self.data / "events/figure01_snapshots.csv"
        data = pd.read_csv(path)
        if len(data) != 80:
            raise ValueError("Figure 1 requires two complete, 20-level, two-sided snapshots")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for ax, (time, sub) in zip(axes, data.groupby("cutoff_ms", sort=True)):
            slopes = []
            for side, color, marker in (("ask", COLORS[1], "D"), ("bid", COLORS[3], "s")):
                rows = sub.loc[sub.side.eq(side)].sort_values("level")
                ax.plot(rows.cumulative_quantity, rows.price, marker=marker, markersize=3, color=color, label=side)
                p, q = rows.price.to_numpy(), rows.quantity.to_numpy()
                low, high = (p[4] - p[0]) / q[1:5].sum(), (p[19] - p[4]) / q[5:20].sum()
                slopes.append(f"{side} S(1,5)={low:.3e}; S(5,20)={high:.3e}")
            hour, remainder = divmod(int(time), 3600000)
            minute, _ = divmod(remainder, 60000)
            ax.set_title(f"600000, 2026-08-17, {hour:02}:{minute:02}:00.000")
            ax.set_xlabel("Cumulative displayed shares")
            ax.text(.02, .02, "\n".join(slopes), transform=ax.transAxes, fontsize=8,
                    bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
            ax.legend(loc="upper left")
        axes[0].set_ylabel("Price (CNY)")
        self.save(fig, "figure01_book_snapshots", "tick", data,
                  "A 股方法示意：固定股票、日期与两个精确时点，横轴为累计深度，纵轴为价格；标注原始斜率，bid 保留负号。不是原文 ALV 数据。",
                  timing="asof exact 10:00 and 11:00, inclusive of all tied events", units="CNY and shares; slope CNY/share",
                  weighting="individual snapshots", paper_pdf_page=36)

    def figure02(self):
        data = pd.read_csv(self.data / "figure02_normalized_shape.csv")
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for h, color, marker in ((0, COLORS[1], "o"), (2, COLORS[0], "s"), (3, COLORS[3], "D")):
            for side in ("ask", "bid"):
                rows = data.loc[data.hour_bin.eq(h) & data.side.eq(side)].sort_values("level")
                ax.plot(rows.normalized_quantity, rows.normalized_price, marker=marker, markersize=3,
                        color=color, label=HOUR_LABELS[h] if side == "ask" else None)
        ax.axhline(0, color="black", linewidth=.7)
        ax.set(xlabel="Normalized cumulative displayed quantity", ylabel="Normalized price (bid plotted negative)",
               title="Figure 2: Average normalized book shape\n" + SAMPLE)
        ax.legend()
        self.save(fig, "figure02_normalized_shape", "tick", data,
                  "逐快照标准化价量后逐档池化平均；midquote 使用买一卖一均值。开盘 09:30–10:30，中段 13:00–13:57，尾盘 13:57–14:57；中段是 57 分钟的 A 股适配。",
                  weighting="all valid trade snapshots pooled; normalize before averaging", units="dimensionless",
                  timing="trade-immediate", paper_pdf_page=37, correction="caption P2_bid treated as midquote typo; use best bid")

    def figure03(self):
        data = pd.read_csv(self.data / "figure03_convexity.csv")
        for clock, group in data.groupby("clock", sort=False):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
            for ax, side in zip(axes, ("ask", "bid")):
                sub = group.loc[group.variable.eq(f"convexity_{side}")].set_index("hour_bin").reindex(range(4))
                ax.plot(range(4), sub["mean"], color=COLORS[1 if side == "ask" else 3], marker="o", label="Mean")
                for col in ("p25", "p75"):
                    ax.plot(range(4), sub[col], "--", color=COLORS[1 if side == "ask" else 3], label=col.upper())
                self.hour_axis(ax)
                ax.set_title(side.capitalize() + " convexity")
                ax.legend(fontsize=8)
            axes[0].set_ylabel("Raw-slope convexity (dimensionless)")
            fig.suptitle(f"Figure 3: Intraday book convexity | {clock}", y=1.04)
            self.save(fig, "figure03_intraday_convexity", clock, group,
                      "先计算股票日时段内的平均 convexity，再跨股票日取均值、25% 和 75% 分位数。虚线是四分位数，不是均值置信区间。",
                      weighting="equal stock-day-hour means", units="dimensionless", timing="trade-immediate" if clock == "tick" else "bar end",
                      paper_pdf_page=38, adaptation=clock != "tick")

    def quantile_figure(self, filename, figure_id, xlabel, caption, page):
        data = pd.read_csv(self.data / filename)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, side in zip(axes, ("ask", "bid")):
            sub = data.loc[data.side.eq(side)].set_index("decile").reindex(range(1, 11))
            for col, style in (("median", "-"), ("p25", "--"), ("p75", "--")):
                ax.plot(range(1, 11), sub[col], style, color=COLORS[1 if side == "ask" else 3],
                        marker="o" if col == "median" else None, markersize=3, label=col)
            ax.set(title=side.capitalize(), xlabel=xlabel, xticks=range(1, 11))
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Raw-slope convexity (dimensionless)")
        fig.suptitle(f"Figure {figure_id}: Convexity and {xlabel.lower()}", y=1.03)
        self.save(fig, f"figure{figure_id:02}_" + ("trade_size" if figure_id == 4 else "daily_volatility"), "tick", data,
                  caption, units="dimensionless", paper_pdf_page=page,
                  weighting=("pooled transaction-level convexity with stock-specific size cutpoints" if figure_id == 4
                             else "stock-day mean convexity within stock-specific daily RV groups"),
                  timing="pre-trade 1ms" if figure_id == 4 else "daily mean trade-immediate convexity; 5-minute calendar RV",
                  bands="empirical Q25/Q50/Q75, NOT confidence intervals")

    def figure06(self):
        data = pd.read_csv(self.data / "figure06_volume_spread.csv")
        for variable, suffix, ylabel in (("mean_trade_shares", "caption_shares", "Mean single-trade size (shares)"),
                                         ("transactions", "text_transactions", "Transactions per stock-day window")):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for ax, name in zip(axes, (variable, "post_book_spread")):
                sub = data.loc[data.variable.eq(name)].set_index("hour_bin").reindex(range(4))
                for col, style in (("mean", "-"), ("p25", "--"), ("p75", "--")):
                    ax.plot(range(4), sub[col], style, color=COLORS[3], marker="o" if col == "mean" else None, label=col)
                self.hour_axis(ax)
                ax.legend(fontsize=8)
            axes[0].set(ylabel=ylabel, title="(a) " + suffix.replace("_", " "))
            axes[1].set(ylabel="20-level depth-weighted spread (CNY)", title="(b) Book spread at trade + 1 ms")
            fig.suptitle("Figure 6: Volume and book spread", y=1.03)
            self.save(fig, "figure06_volume_spread_" + suffix, "tick", data.loc[data.variable.isin([variable, "post_book_spread"])],
                      "盘口 spread 按成交后 1 ms 的双侧 20 档深度加权价格差计算，先股票日时段均值再跨股票日取均值和四分位数。原文 caption 的股数与正文的笔数口径不同，两个版本并列保存；caption 版的平均单笔股数是本项目明确的聚合选择。",
                      units=ylabel + "; CNY spread", weighting="equal stock-day-hour means", timing="post-trade 1ms inclusive",
                      volume_variant=suffix, paper_pdf_page=40,
                      partial_window="13:00-13:57 has 57 min; per-minute transaction counts saved separately")

    def descriptive(self):
        self.figure01()
        self.figure02()
        self.figure03()

    def events(self):
        self.quantile_figure("figure04_trade_size.csv", 4, "Stock-specific trade-size decile",
                             "每股全月原始交易股数确定十分位切点；用成交前 1 ms 的完整盘口计算 convexity，再在交易级分组求 Q25/Q50/Q75。同量交易不拆分，重复切点造成的空组留空。", 39)
        self.quantile_figure("figure05_volatility.csv", 5, "Stock-specific daily RV decile",
                             "日 RV 为 session 内五分钟 midquote 对数收益平方和；每股按 22 个交易日的 RV 分组，对股票日平均 convexity 求 Q25/Q50/Q75。每股每组通常只有 2–3 天，此图属于探索性结果，不能据此保证稳定关系。", 40)
        self.figure06()

    def hourly_pair(self, panel, clock, scope="all", sensitivity=False):
        # Eq.4 for Fig.7, Eq.5 for Fig.8; alternative specs have explicit filenames.
        spec7, spec8 = (SPECIFICATIONS[::-1] if sensitivity else SPECIFICATIONS)
        suffix = ("_common3" if scope == "common3" else "") + ("_spec_sensitivity" if sensitivity else "")
        good = panel.loc[panel.status.eq("ok")]
        p7 = good.loc[good.specification.eq(spec7)]
        rows = []
        for h in range(4):
            sub = p7.loc[p7.hour_bin.eq(h)]
            row = {"hour_bin": h, "n": len(sub)}
            for name in BETA_NAMES:
                row[name] = sub[name].mean() if name in sub else np.nan
                row[name + "_bps"] = row[name] * 10000
            rows.append(row)
        graph = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, (name, label) in enumerate(zip(BETA_NAMES, ["Ask low", "Ask high", "Bid low", "Bid high"])):
            ax.plot(range(4), graph[name + "_bps"], "--" if i % 2 else "-", color=COLORS[i], marker="o", label=label)
        ax.axhline(0, color="black", linewidth=.7)
        self.hour_axis(ax)
        ax.set(ylabel="Immediate return effect (bps / unit log slope)", title=f"Figure 7 | {clock} | {spec7} | {scope}")
        ax.legend(ncol=2)
        self.save(fig, "figure07_immediate_effects" + suffix, clock, graph,
                  "每股票日时段独立 OLS；可用观测至少 100 且设计满秩。取收益方程四个 slope 一阶系数，再跨股票日等权平均；真实符号不作强制，实线近端、虚线远端。",
                  specification=spec7, scope=scope, units="raw coefficients in CSV; displayed bps", min_nobs=100,
                  weighting="equal eligible stock-day-hour coefficients", paper_pdf_page=41)
        p8 = good.loc[good.specification.eq(spec8)]
        stats8, cuts8 = [], []
        for side in ("ask", "bid"):
            values, cuts = convexity_effect_bins(p8, side)
            if not values.empty:
                stats8.append(values)
                cuts8.append(cuts)
        if not stats8:
            raise ValueError(f"No eligible hourly cells for Figure 8: {clock}")
        result = pd.concat(stats8, ignore_index=True)
        for name in ("mean", "ci_low", "ci_high"):
            result[name + "_bps"] = result[name] * 10000
        pd.concat(cuts8).to_csv(self.data / f"figure08_cutpoints_{clock}{suffix}.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, side in zip(axes, ("ask", "bid")):
            sub = result.loc[result.side.eq(side)].set_index("decile").reindex(range(1, 11))
            for col, style in (("mean_bps", "-"), ("ci_low_bps", "--"), ("ci_high_bps", "--")):
                ax.plot(range(1, 11), sub[col], style, color=COLORS[1 if side == "ask" else 3],
                        marker="o" if col == "mean_bps" else None, markersize=3)
            ax.axhline(0, color="black", linewidth=.7)
            ax.set(title=side.capitalize(), xlabel="Pooled eligible hour-convexity decile", xticks=range(1, 11))
        axes[0].set_ylabel("High minus low immediate effect (bps)")
        fig.suptitle(f"Figure 8 | {clock} | {spec8} | {scope}", y=1.03)
        self.save(fig, "figure08_convexity_effects" + suffix, clock, result,
                  "以同一股票日时段平均 convexity 分十分位组；画远端减近端即时系数差的均值及 95% 区间。bid 不取绝对值。区间按整交易日聚类 bootstrap，固定分位切点、2,000 次、种子 20261028，是项目推断选择；只有 22 个日期，区间稳定性有限。",
                  specification=spec8, scope=scope, units="raw delta in CSV; displayed bps", min_nobs=100,
                  weighting="equal eligible stock-day-hour deltas", paper_pdf_page=42,
                  ci_method="date-cluster percentile bootstrap, fixed original decile boundaries", bootstrap_repetitions=2000,
                  random_seed=20261028, convexity_mean_scope="all valid snapshots in the same eligible stock-day-hour")

    def hourly(self):
        panels, coverage, table6 = {}, [], []
        for clock in ("tick", "time_3s", "volume_20000", "time_100ms"):
            path = self.data / f"hourly_{clock}.csv"
            if not path.exists():
                continue
            panel = pd.read_csv(path)
            panels[clock] = panel
            c = panel.groupby(["clock", "specification", "symbol", "status"], dropna=False).size().rename("cells").reset_index()
            coverage.append(c)
            if clock != "time_100ms":
                self.hourly_pair(panel, clock)
                self.hourly_pair(panel, clock, sensitivity=True)
                for spec in SPECIFICATIONS:
                    tab = table6_clustered(panel.loc[panel.specification.eq(spec)])
                    tab["clock"], tab["specification"] = clock, spec
                    table6.append(tab)
        if coverage:
            pd.concat(coverage).to_csv(self.data / "hourly_coverage_by_stock.csv", index=False)
        if table6:
            target = self.output / "tables"
            target.mkdir(parents=True, exist_ok=True)
            pd.concat(table6).to_csv(target / "table6_hour_dummies.csv", index=False)
        clocks = ["tick", "time_3s", "volume_20000"]
        if all(c in panels for c in clocks):
            common_frames = {c: [] for c in clocks}
            common_counts = []
            keys = ["symbol", "date", "hour_bin", "specification"]
            for spec in SPECIFICATIONS:
                sets = [set(map(tuple, panels[c].loc[panels[c].status.eq("ok") & panels[c].specification.eq(spec), keys].to_numpy())) for c in clocks]
                common = set.intersection(*sets)
                common_counts.append({"specification": spec, "eligible_common_cells": len(common)})
                for c in clocks:
                    mask = [tuple(row) in common for row in panels[c][keys].to_numpy()]
                    common_frames[c].append(panels[c].loc[mask])
            pd.DataFrame(common_counts).to_csv(self.data / "hourly_common3_coverage.csv", index=False)
            for clock, pieces in common_frames.items():
                self.hourly_pair(pd.concat(pieces), clock, scope="common3")
        if "time_100ms" in panels:
            panel = panels["time_100ms"]
            for spec in SPECIFICATIONS:
                good = panel.loc[panel.status.eq("ok") & panel.specification.eq(spec)]
                rows = []
                fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
                for ax, effect in zip(axes, ("immediate", "cumulative")):
                    for i, slope in enumerate(SLOPE_VARIABLES):
                        column = slope + "::volume_" + effect
                        byhour = good.groupby("hour_bin")[column].agg(["median", "count"]).reindex(range(4))
                        ax.plot(range(4), byhour["median"], "--" if i % 2 else "-", color=COLORS[i],
                                marker="o", label=["Ask low", "Ask high", "Bid low", "Bid high"][i])
                        rows.extend({"hour_bin": h, "slope": slope, "effect": effect,
                                     "median": byhour.loc[h, "median"], "n": byhour.loc[h, "count"]} for h in range(4))
                    self.hour_axis(ax)
                    ax.set_title(effect.capitalize() + " effect")
                    ax.legend(fontsize=8)
                    ax.axhline(0, color="black", linewidth=.7)
                axes[0].set_ylabel("Change in log slope per signed share")
                fig.suptitle(f"Figure A.1 | 100 ms | {spec}", y=1.03)
                name = "figureA1_signed_volume" + ("_eq4_sensitivity" if spec == SPECIFICATIONS[0] else "")
                self.save(fig, name, "time_100ms", pd.DataFrame(rows),
                          "完整事件流 100 ms 采样，x 为区间净成交股数。每股票日时段估计 slope 方程，即时取 x_lag1，累计取 x_lag1–5 之和（不含 x_t）；按时段报告跨股票日中位数。最少 100 条可用观测并要求满秩是延续小时分析的项目选择。",
                          specification=spec, units="change in log slope per signed share", timing="100ms bars at end-1ms",
                          weighting="median across eligible stock-day-hour coefficients", paper_pdf_page=56)

    def index(self):
        entries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.manifests.glob("*.json"))]
        pd.DataFrame(entries).to_csv(self.output / "figure_manifest.csv", index=False)
        return entries
