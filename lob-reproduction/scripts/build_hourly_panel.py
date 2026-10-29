import argparse
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hourly_estimation import CLOCK_DIRECTORIES, build_hourly_panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clocks", nargs="+", choices=list(CLOCK_DIRECTORIES), default=list(CLOCK_DIRECTORIES))
    args = parser.parse_args()
    for clock in args.clocks:
        panel = build_hourly_panel(ROOT, clock, ROOT / "outputs/paper_figures/plot_data")
        print(panel.groupby(["specification", "status"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
