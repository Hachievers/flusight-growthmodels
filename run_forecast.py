"""Command-line entry point.

Example:
    python run_forecast.py --target-data path/to/target-hospital-admissions.csv \
        --reference-date 2026-12-05 --out model-output/AAdeoye-GrowthModels
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import time

from growthmodels.forecast import build_submission, next_saturday

TEAM, MODEL = "AAdeoye", "GrowthModels"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-data", required=True)
    ap.add_argument("--reference-date", help="Saturday after submission (YYYY-MM-DD)")
    ap.add_argument("--out", default=f"model-output/{TEAM}-{MODEL}")
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--error", default="normal", choices=["normal", "poisson", "negbin"])
    ap.add_argument("--n-boot", type=int, default=60)
    ap.add_argument("--locations", nargs="*")
    a = ap.parse_args()

    ref = (dt.date.fromisoformat(a.reference_date) if a.reference_date
           else next_saturday(dt.date.today()))
    t0 = time.time()
    sub, log = build_submission(a.target_data, ref, a.window, a.error, a.n_boot,
                                locations=a.locations)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{ref.isoformat()}-{TEAM}-{MODEL}.csv")
    sub.to_csv(path, index=False)
    os.makedirs("logs", exist_ok=True)  # keep logs OUT of model-output (the hub accepts only forecast files)
    log.to_csv(os.path.join("logs", f"{ref.isoformat()}-{MODEL}-run-log.csv"), index=False)
    print(f"wrote {path}: {len(sub)} rows, {sub.location.nunique()} locations, {time.time()-t0:.0f}s")
    print(log.models.value_counts().to_string())


if __name__ == "__main__":
    main()
