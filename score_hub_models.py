"""Score published FluSight hub forecasts (e.g., FluSight-ensemble, FluSight-baseline)
for the same reference dates, locations and horizons as backtest.py, so the
retrospective results can be put next to the real-time CDC ensemble.

Note: hub forecasts were made in real time on data as reported then; our
retrospective forecasts use finalized data. The comparison therefore favours
our models and must be described that way.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

from backtest import Q, wis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True, help="path to FluSight-forecast-hub")
    ap.add_argument("--models", nargs="*", default=["FluSight-ensemble", "FluSight-baseline"])
    ap.add_argument("--start", default="2025-11-22")
    ap.add_argument("--end", default="2026-04-25")
    ap.add_argument("--out", default="hub_scores.csv")
    a = ap.parse_args()
    truth = pd.read_csv(os.path.join(a.hub, "target-data/target-hospital-admissions.csv"),
                        dtype={"location": str}, parse_dates=["date"]).dropna(subset=["value"])
    truth = truth.set_index(["location", "date"]).value
    rows = []
    for m in a.models:
        for f in sorted(glob.glob(os.path.join(a.hub, "model-output", m, "*.csv"))):
            ref = os.path.basename(f)[:10]
            if not (a.start <= ref <= a.end):
                continue
            d = pd.read_csv(f, dtype={"location": str, "output_type_id": str})
            d = d[(d.target == "wk inc flu hosp") & (d.output_type == "quantile") & d.horizon.between(0, 3)]
            d["q"] = d.output_type_id.astype(float)
            for (loc, h), g in d.groupby(["location", "horizon"]):
                g = g.set_index("q").reindex(Q)
                if g.value.isna().any():
                    continue
                ted = pd.Timestamp(g.target_end_date.iloc[0])
                if (loc, ted) not in truth.index:
                    continue
                y = float(truth[(loc, ted)])
                qs = g.value.to_numpy(dtype=float)
                rows.append(dict(location=loc, reference_date=ref, horizon=int(h), model=m, truth=y,
                                 median=qs[Q == 0.5][0], wis=wis(qs, y),
                                 cov50=qs[Q == 0.25][0] <= y <= qs[Q == 0.75][0],
                                 cov95=qs[np.isclose(Q, 0.025)][0] <= y <= qs[np.isclose(Q, 0.975)][0]))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
