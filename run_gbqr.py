"""Weekly FluSight forecast with the pooled gradient-boosted quantile regression model.

Example (run on Wednesday, after the hub updates its target data):
    python run_gbqr.py --hosp target-hospital-admissions.csv --ed target-ed-visits-prop.csv \
        --locations locations.csv --reference-date 2026-12-05
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd

from growthmodels.gbqr import forecast

TEAM, MODEL = "AAdeoye", "GBQR"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosp", required=True, help="hub target-data/target-hospital-admissions.csv")
    ap.add_argument("--ed", required=True, help="hub target-data/target-ed-visits-prop.csv")
    ap.add_argument("--locations", required=True, help="hub auxiliary-data/locations.csv")
    ap.add_argument("--reference-date", required=True, help="Saturday after the Wednesday deadline")
    ap.add_argument("--out", default=f"model-output/{TEAM}-{MODEL}")
    a = ap.parse_args()

    t0 = time.time()
    ref = pd.Timestamp(a.reference_date)
    hosp = pd.read_csv(a.hosp, dtype={"location": str}, parse_dates=["date"]).dropna(subset=["value"])
    ed = pd.read_csv(a.ed, dtype={"location": str}, parse_dates=["date"]).dropna(subset=["value"])
    loc = pd.read_csv(a.locations, dtype={"location": str})
    pop = loc.set_index("location")["population"].astype(float)
    print(f"latest hospital data: {hosp.date.max().date()}  latest ED data: {ed.date.max().date()}")

    fc = forecast(hosp, ed, pop, ref, horizons=(-1, 0, 1, 2, 3))
    fc.insert(0, "reference_date", ref.date().isoformat())
    fc.insert(1, "target", "wk inc flu hosp")
    fc["output_type"] = "quantile"
    fc["value"] = fc["value"].round(2)
    fc = fc[["reference_date", "target", "horizon", "target_end_date", "location",
             "output_type", "output_type_id", "value"]]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{ref.date().isoformat()}-{TEAM}-{MODEL}.csv")
    fc.to_csv(path, index=False)
    print(f"wrote {path}: {len(fc)} rows, {fc.location.nunique()} locations, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
