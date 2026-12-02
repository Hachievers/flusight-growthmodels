"""Real-time (vintage) retrospective evaluation of the GBQR model on 2025-26.

For each Saturday reference date r, the model sees only the data snapshot the
hub had on the Wednesday before (as_of <= r - 3 days), from
target-data/time-series.csv, including the reporting delays and revisions of
that moment. Forecasts are scored against the final values in
target-hospital-admissions.csv, the same way the FluSight forecasts are.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from backtest import Q, wis
from growthmodels.gbqr import forecast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True)
    ap.add_argument("--start", default="2025-11-22")
    ap.add_argument("--end", default="2026-04-25")
    ap.add_argument("--out", default="gbqr_backtest.csv")
    ap.add_argument("--n-estimators", type=int, default=300)
    a = ap.parse_args()

    ts = pd.read_csv(os.path.join(a.hub, "target-data/time-series.csv"), dtype={"location": str},
                     parse_dates=["as_of", "target_end_date"])
    final = pd.read_csv(os.path.join(a.hub, "target-data/target-hospital-admissions.csv"),
                        dtype={"location": str}, parse_dates=["date"]).dropna(subset=["value"])
    truth = final.set_index(["location", "date"])["value"]
    loc = pd.read_csv(os.path.join(a.hub, "auxiliary-data/locations.csv"), dtype={"location": str})
    pop = loc.set_index("location")["population"].astype(float)
    vintages = np.sort(ts["as_of"].unique())

    rows = []
    for r in pd.date_range(a.start, a.end, freq="7D"):
        ok = vintages[vintages <= r - pd.Timedelta(days=3)]
        if not len(ok):
            continue
        v = ts[ts["as_of"] == ok[-1]].rename(columns={"target_end_date": "date", "observation": "value"})
        hosp = v[v["target"] == "wk inc flu hosp"][["location", "date", "value"]].dropna()
        ed = v[v["target"] == "wk inc flu prop ed visits"][["location", "date", "value"]].dropna()
        fc = forecast(hosp, ed, pop, r, horizons=(0, 1, 2, 3), n_estimators=a.n_estimators)
        for (l, h, ted), g in fc.groupby(["location", "horizon", "target_end_date"]):
            key = (l, pd.Timestamp(ted))
            if key not in truth.index:
                continue
            y = float(truth[key])
            qs = g.sort_values("output_type_id")["value"].to_numpy()
            rows.append(dict(location=l, reference_date=r.date().isoformat(), horizon=h, model="GBQR",
                             as_of=str(pd.Timestamp(ok[-1]).date()), truth=y, median=qs[Q == 0.5][0],
                             wis=wis(qs, y), cov50=qs[Q == 0.25][0] <= y <= qs[Q == 0.75][0],
                             cov95=qs[np.isclose(Q, .025)][0] <= y <= qs[np.isclose(Q, .975)][0]))
        print(r.date(), "as_of", pd.Timestamp(ok[-1]).date(), len(rows), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
