"""Resume the caption plan without overwriting completed tick/20k experiments."""

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.paper_data import add_run_diagnostics, write_parquet_batches


def command(*arguments):
    subprocess.run([sys.executable, "-X", "utf8", "-u", *arguments], cwd=ROOT, check=True)


def monthly(clock):
    path = ROOT / f"configs/monthly_{clock}.yaml"
    config = json.loads(path.read_text(encoding="utf-8"))
    output = ROOT / config["pipeline"]["output_directory"]
    summary_path = output / "run_summary.json"
    if summary_path.exists():
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        if (old["data_source"] != config["data"]["input_path"] or old["var_lags"] != 5
                or old["newey_west_bandwidth"] != 5 or old["stock_days"] != 220):
            raise ValueError(f"Existing {clock} experiment differs: inspect it rather than overwrite")
        required = [output / "tables" / name for name in (
            "table2_effects.csv", "table3_h1.csv", "table4_h2.csv", "table5_h3.csv")]
        required += [output / "coefficients/model_diagnostics.csv", output / "coefficients/slope_effects.csv",
                     output / "hypothesis_tests/h1_h3.csv",
                     ROOT / config["pipeline"]["processed_directory"] / "manifest.csv"]
        if all(p.exists() for p in required):
            print(f"monthly {clock}: preserve completed experiment", flush=True)
            return
        raise FileNotFoundError(f"Completed {clock} experiment has missing artifacts; inspect rather than overwrite it")
    command("scripts/run_pipeline.py", "--config", str(path))


def main():
    for clock in ("tick", "time_3s", "volume_20000"):
        monthly(clock)
    command("scripts/build_paper_data.py")
    # Older completed replay chunks are valid cached numerical inputs. Upgrade
    # optional causal diagnostics without replaying events or changing model inputs.
    manifest = pd.read_csv(ROOT / "data/processed/monthly_time_100ms_variables/manifest.csv")
    for e in manifest.to_dict("records"):
        path = ROOT / e["path"]
        data = pd.read_parquet(path)
        if "same_direction_run_length" not in data:
            add_run_diagnostics(data)
            write_parquet_batches(data, path)
    monthly("time_100ms")
    command("scripts/build_hourly_panel.py")
    for phase in ("descriptive", "events", "hourly", "tables"):
        command("scripts/build_paper_figures.py", "--phase", phase)
    command("scripts/audit_paper_outputs.py")


if __name__ == "__main__":
    main()
