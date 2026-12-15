""" perform the entire process in one run """

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIPELINE = ["03_precip", "02_peaks", "02b_literature", "04_windows", "05_metrics", "06_build_features"]


def run(script: str, *args: str) -> None:
    print(f"\n==== {script}", flush=True)
    rc = subprocess.call([sys.executable, "-u", str(REPO / "scripts" / f"{script}.py"), *args], cwd=REPO)
    if rc:
        sys.exit(f"{script} failed (exit {rc}); every step resumes from its cache, so rerun once fixed")


if __name__ == "__main__":
    config = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--skip-inputs" not in sys.argv:
        run("001_build_inputs", *(["--config", config[0]] if config else []))
    for s in PIPELINE:
        run(s, *config)
