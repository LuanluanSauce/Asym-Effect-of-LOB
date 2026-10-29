"""Export Tables 2-5 with cross-stock counts and explicit coefficient units."""

from pathlib import Path

import pandas as pd

from .hypothesis_tests import bonferroni_min_p, summarize_effects


def export_paper_tables(
    effects: pd.DataFrame, tests: pd.DataFrame, directory: Path
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    table2 = summarize_effects(effects)
    # Paper-scale display: basis points of log return per one-unit log slope.
    for col in ("mean", "median", "std"):
        table2[col + "_bps"] = 10_000 * table2[col]
    table2.to_csv(directory / "table2_effects.csv", index=False)

    h1 = tests[tests["hypothesis"].eq("H1")]
    rows = []
    for side, group in h1.groupby("side", sort=False):
        delta = group["restriction_estimate"]  # low minus high, signed coefficients
        reject = group["p_value"].lt(0.05)
        rows.append({
            "side": side, "stocks": len(group),
            "low_less_than_high": int(delta.lt(0).sum()),
            "low_greater_than_high": int(delta.gt(0).sum()),
            "rejected_at_5pct": int(reject.sum()),
            "rejection_rate": float(reject.mean()),
            "rejected_low_less_than_high": int((reject & delta.lt(0)).sum()),
            "rejected_low_greater_than_high": int((reject & delta.gt(0)).sum()),
            "bonferroni_min_p": bonferroni_min_p(group["p_value"]),
        })
    pd.DataFrame(rows).to_csv(directory / "table3_h1.csv", index=False)

    rows = []
    for side, group in tests[tests["hypothesis"].eq("H2")].groupby("side", sort=False):
        rows.append({
            "side": side, "stocks": len(group),
            "mean_f_statistic": group["f_statistic"].mean(),
            "median_f_statistic": group["f_statistic"].median(),
            "std_f_statistic": group["f_statistic"].std(ddof=1),
            "rejected_at_5pct": int(group["p_value"].lt(0.05).sum()),
            "rejection_rate": float(group["p_value"].lt(0.05).mean()),
            "bonferroni_min_p": bonferroni_min_p(group["p_value"]),
        })
    pd.DataFrame(rows).to_csv(directory / "table4_h2.csv", index=False)

    rows = []
    for (side, slope), group in tests[tests["hypothesis"].eq("H3")].groupby(
        ["side", "slope"], sort=False
    ):
        delta = group["restriction_estimate"]
        reject = group["p_value"].lt(0.05)
        rows.append({
            "side": side, "slope": slope, "stocks": len(group),
            "mean_difference_bps": delta.mean() * 10_000,
            "median_difference_bps": delta.median() * 10_000,
            "std_difference_bps": delta.std(ddof=1) * 10_000,
            "positive": int(delta.gt(0).sum()), "negative": int(delta.lt(0).sum()),
            "significantly_positive": int((reject & delta.gt(0)).sum()),
            "significantly_negative": int((reject & delta.lt(0)).sum()),
            "rejected_at_5pct": int(reject.sum()), "rejection_rate": float(reject.mean()),
            "bonferroni_min_p": bonferroni_min_p(group["p_value"]),
        })
    pd.DataFrame(rows).to_csv(directory / "table5_h3.csv", index=False)
