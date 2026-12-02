"""Retrospective evaluation on the 2025-26 influenza season.

For each forecast date, data are truncated at the previous Saturday
(reference_date - 7 days), mimicking a Wednesday submission. Forecasts for
horizons 0-3 are scored against the final reported values with the weighted
interval score (WIS), plus 50%/95% interval coverage and absolute error of the
median. Limitation: uses finalized data, not as-of (vintage) data, so reporting
revisions are ignored.
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import multiprocessing as mp

import numpy as np
import pandas as pd

from growthmodels.forecast import QUANTILES, baseline_samples
from growthmodels.models import MODEL_NAMES, bootstrap_forecast

Q = np.array(QUANTILES)


def wis(qs: np.ndarray, y: float) -> float:
    """Weighted interval score from the 23 FluSight quantiles (Bracher et al. 2021)."""
    med = qs[Q == 0.5][0]
    alphas, score = [], 0.5 * abs(y - med)
    for a in sorted({round(2 * q, 3) for q in Q if q < 0.5}):
        lo, hi = qs[np.isclose(Q, a / 2)][0], qs[np.isclose(Q, 1 - a / 2)][0]
        is_ = (hi - lo) + 2 / a * max(lo - y, 0) + 2 / a * max(y - hi, 0)
        score += a / 2 * is_
        alphas.append(a)
    return score / (len(alphas) + 0.5)


def run_one(args):
    loc, ref, window, error, n_boot, seed, df_loc, anchor = args
    rng = np.random.default_rng(seed)
    last = ref - dt.timedelta(days=7)
    s = df_loc[(df_loc.date <= pd.Timestamp(last)) & (df_loc.date >= pd.Timestamp("2025-08-01"))]
    vals = s.value.to_numpy()
    if len(vals) < window + 1:
        return []
    y, c0 = vals[-window:], float(vals[:-window].sum())
    truth = df_loc.set_index("date").value
    sims = {}
    for m in MODEL_NAMES:
        smp = bootstrap_forecast(m, np.maximum(y, 0.5), 4, error, n_boot, rng, c0, anchor=anchor)
        if smp is not None:
            idx = rng.choice(len(smp), size=n_boot, replace=len(smp) < n_boot)
            sims[m] = smp[idx]
    if sims:
        sims["ENS"] = np.vstack(list(sims.values()))
    sims["BASE"] = baseline_samples(vals[-window:], 4, n_boot * 3, rng)
    if "ENS" in sims:
        # hybrid: growth-model ensemble pooled 50/50 with the baseline
        sims["HYB"] = np.vstack([sims["ENS"], sims["BASE"][: len(sims["ENS"])]])
    rows = []
    for h in range(4):
        ted = pd.Timestamp(ref + dt.timedelta(weeks=h))
        if ted not in truth.index:
            continue
        yt = float(truth[ted])
        for name, smp in sims.items():
            qs = np.maximum.accumulate(np.maximum(np.quantile(smp[:, h], Q), 0))
            rows.append(dict(anchor=anchor, location=loc, reference_date=ref.isoformat(), horizon=h, model=name,
                             window=window, error=error, truth=yt, median=qs[Q == 0.5][0],
                             wis=wis(qs, yt), cov50=qs[Q == 0.25][0] <= yt <= qs[Q == 0.75][0],
                             cov95=qs[np.isclose(Q, 0.025)][0] <= yt <= qs[np.isclose(Q, 0.975)][0]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-data", required=True)
    ap.add_argument("--out", default="backtest_results.csv")
    ap.add_argument("--locations", nargs="*", default=["US", "06", "48", "12", "36", "42", "17", "39", "13", "37", "26"])
    ap.add_argument("--windows", nargs="*", type=int, default=[6, 8, 10])
    ap.add_argument("--errors", nargs="*", default=["negbin", "normal"])
    ap.add_argument("--start", default="2025-11-22")
    ap.add_argument("--end", default="2026-04-25")
    ap.add_argument("--n-boot", type=int, default=30)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--anchor", type=int, default=1)
    a = ap.parse_args()
    df = pd.read_csv(a.target_data, dtype={"location": str}, parse_dates=["date"]).dropna(subset=["value"])
    refs = pd.date_range(a.start, a.end, freq="7D").date
    jobs = []
    for i, (loc, ref, w, e) in enumerate(itertools.product(a.locations, refs, a.windows, a.errors)):
        jobs.append((loc, ref, w, e, a.n_boot, 1000 + i, df[df.location == loc].sort_values("date"), bool(a.anchor)))
    with mp.Pool(a.procs) as pool:
        out = [r for rows in pool.imap_unordered(run_one, jobs, chunksize=4) for r in rows]
    pd.DataFrame(out).to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(out)} scored forecasts")


if __name__ == "__main__":
    main()
