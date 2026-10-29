"""Rebuild scientific plots from bounded stock/day inputs and saved model panels."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.plot_data import build_descriptive_data, build_event_plot_data, compare_monthly_tables
from src.plotting import PaperPlotter
from src.streaming_pipeline import peak_working_set_mb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "descriptive", "events", "hourly", "tables"], default="all")
    args = parser.parse_args()
    start = time.perf_counter()
    plotter = PaperPlotter(ROOT)
    if args.phase in ("all", "descriptive"):
        build_descriptive_data(ROOT, plotter.data)
        plotter.descriptive()
    if args.phase in ("all", "events"):
        build_event_plot_data(ROOT, plotter.data)
        plotter.events()
    if args.phase in ("all", "hourly"):
        plotter.hourly()
    if args.phase in ("all", "tables", "descriptive"):
        compare_monthly_tables(ROOT, plotter.output / "tables")
    index = plotter.index()
    summary = {"phase": args.phase, "figure_sets": len(index), "elapsed_seconds": time.perf_counter() - start,
               "peak_working_set_mb": peak_working_set_mb()}
    (plotter.output / f"run_summary_{args.phase}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
