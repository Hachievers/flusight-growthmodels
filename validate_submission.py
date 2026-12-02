"""Quick local checks of a FluSight submission file against the hub's tasks.json.

This is a convenience pre-check only. The hub runs the official hubValidations
checks automatically on the pull request.
"""
from __future__ import annotations

import datetime as dt
import json
import sys

import pandas as pd

COLS = ["reference_date", "target", "horizon", "target_end_date", "location",
        "output_type", "output_type_id", "value"]


def main(sub_path: str, tasks_path: str) -> int:
    tasks = json.load(open(tasks_path))
    mt = [m for m in tasks["rounds"][0]["model_tasks"]
          if "wk inc flu hosp" in (m["task_ids"]["target"]["optional"] or [])][0]
    q_req = set(mt["output_type"]["quantile"]["output_type_id"]["required"])
    locs = set(mt["task_ids"]["location"]["optional"])
    refs = set(mt["task_ids"]["reference_date"]["optional"])
    hz = set(mt["task_ids"]["horizon"]["optional"])

    d = pd.read_csv(sub_path, dtype={"location": str})
    errs = []
    if list(d.columns) != COLS and set(d.columns) != set(COLS):
        errs.append(f"columns {list(d.columns)}")
    ref = d.reference_date.unique()
    if len(ref) != 1 or ref[0] not in refs:
        errs.append(f"reference_date {ref}")
    if not set(d.location) <= locs:
        errs.append(f"bad locations {set(d.location) - locs}")
    if not set(d.horizon) <= hz:
        errs.append(f"bad horizons {set(d.horizon) - hz}")
    r = dt.date.fromisoformat(ref[0])
    exp = d.horizon.map(lambda h: (r + dt.timedelta(weeks=int(h))).isoformat())
    if (exp != d.target_end_date).any():
        errs.append("target_end_date != reference_date + 7*horizon")
    if (d.value < 0).any():
        errs.append("negative values")
    for (loc, h), g in d.groupby(["location", "horizon"]):
        if set(g.output_type_id) != q_req:
            errs.append(f"{loc} h{h}: quantile set mismatch")
        v = g.sort_values("output_type_id").value.to_numpy()
        if (v[1:] < v[:-1]).any():
            errs.append(f"{loc} h{h}: quantiles not monotone")
    fname = sub_path.rsplit("/", 1)[-1]
    if not fname.startswith(ref[0] + "-"):
        errs.append("file name date != reference_date")
    print("OK" if not errs else "\n".join(errs[:30]))
    print(f"{len(d)} rows, {d.location.nunique()} locations, horizons {sorted(d.horizon.unique())}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
