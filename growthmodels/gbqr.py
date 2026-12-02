"""Pooled gradient-boosted quantile regression (GBQR) for weekly influenza
hospital admissions.

One model is trained across all locations and past seasons. It predicts the
change in log admission rate (per 100,000) from the last observed week to the
target week, separately for each of the 23 FluSight quantile levels, using
features that describe the recent trajectory:

* current log rate and its changes over the last 1, 2 and 3 weeks
* log share of emergency department visits due to influenza and its recent
  change (NSSP, from the FluSight hub), when available
* the same trajectory features for the national series
* how far the current level is below the season-to-date peak
* week of the season (seasonal timing) and the forecast step (1-5 weeks)

Training uses only data available at the forecast date. Quantiles are
converted back to counts with each location's population, and crossings are
removed by sorting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .forecast import QUANTILES

EPS = 0.01  # added to rates (per 100k) before taking logs


def season_start(d: pd.Timestamp) -> pd.Timestamp:
    y = d.year if d.month >= 8 else d.year - 1
    return pd.Timestamp(f"{y}-08-01")


def build_panel(hosp: pd.DataFrame, ed: pd.DataFrame | None, pop: pd.Series) -> pd.DataFrame:
    """Weekly panel: location, date, count, lrate, led (log ED share)."""
    h = hosp[["location", "date", "value"]].rename(columns={"value": "count"}).copy()
    h = h[h.location.isin(pop.index)]
    h["lrate"] = np.log(h["count"] / h.location.map(pop) * 1e5 + EPS)
    if ed is not None and len(ed):
        e = ed[["location", "date", "value"]].rename(columns={"value": "ed"})
        h = h.merge(e, on=["location", "date"], how="left")
        h["led"] = np.log(h["ed"].clip(lower=1e-5))
    else:
        h["led"] = np.nan
    return h.sort_values(["location", "date"]).reset_index(drop=True)


def _location_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.set_index("date").asfreq("7D")  # exposes reporting gaps as NaN
    f = pd.DataFrame(index=g.index)
    f["lr0"] = g["lrate"]
    for k in (1, 2, 3):
        f[f"dlr{k}"] = g["lrate"] - g["lrate"].shift(k)
    f["led0"] = g["led"]
    f["dled1"] = g["led"] - g["led"].shift(1)
    f["dled2"] = g["led"] - g["led"].shift(2)
    seas = pd.Series([season_start(d) for d in g.index], index=g.index)
    run_max = g["lrate"].groupby(seas).cummax()
    f["below_peak"] = run_max - g["lrate"]
    f["season_week"] = ((pd.Series(g.index, index=g.index) - seas).dt.days // 7).astype(float)
    return f


def features(panel: pd.DataFrame) -> pd.DataFrame:
    out = []
    for loc, g in panel.groupby("location"):
        f = _location_features(g)
        f["location"] = loc
        out.append(f.reset_index())
    F = pd.concat(out, ignore_index=True)
    nat = F[F.location == "US"].set_index("date")[["lr0", "dlr1", "dlr2", "led0", "dled1"]]
    nat.columns = ["us_" + c for c in nat.columns]
    return F.merge(nat, left_on="date", right_index=True, how="left")


FEATS = ["lr0", "dlr1", "dlr2", "dlr3", "led0", "dled1", "dled2", "below_peak", "season_week",
         "us_lr0", "us_dlr1", "us_dlr2", "us_led0", "us_dled1", "step"]


def training_rows(F: pd.DataFrame, max_step: int = 5) -> pd.DataFrame:
    rows = []
    lr = F.set_index(["location", "date"])["lr0"]
    for step in range(1, max_step + 1):
        t = F.copy()
        t["step"] = step
        target_date = t["date"] + pd.Timedelta(weeks=step)
        t["y"] = lr.reindex(list(zip(t["location"], target_date))).to_numpy() - t["lr0"].to_numpy()
        rows.append(t)
    T = pd.concat(rows, ignore_index=True)
    return T.dropna(subset=["y", "lr0", "dlr1"])


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, n_estimators: int = 300,
                learning_rate: float = 0.03, num_leaves: int = 15, min_child_samples: int = 40,
                seed: int = 0) -> np.ndarray:
    """Return an array (len(test), 23) of predicted change-in-log-rate quantiles."""
    import lightgbm as lgb

    preds = np.empty((len(test), len(QUANTILES)))
    for j, q in enumerate(QUANTILES):
        m = lgb.LGBMRegressor(objective="quantile", alpha=float(q), n_estimators=n_estimators,
                              learning_rate=learning_rate, num_leaves=num_leaves,
                              min_child_samples=min_child_samples, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=seed, verbose=-1)
        m.fit(train[FEATS], train["y"])
        preds[:, j] = m.predict(test[FEATS])
    return np.sort(preds, axis=1)


def forecast(hosp: pd.DataFrame, ed: pd.DataFrame | None, pop: pd.Series, reference_date: pd.Timestamp,
             horizons=(-1, 0, 1, 2, 3), **kw) -> pd.DataFrame:
    """Forecast counts for every location using all data in `hosp`/`ed` (as available now)."""
    panel = build_panel(hosp, ed, pop)
    F = features(panel)
    last = panel.groupby("location")["date"].max()
    train = training_rows(F)
    tests = []
    for loc, d_last in last.items():
        row = F[(F.location == loc) & (F.date == d_last)]
        for h in horizons:
            ted = reference_date + pd.Timedelta(weeks=h)
            step = (ted - d_last).days // 7
            if step < 1:
                continue
            r = row.copy()
            r["step"] = step
            r["horizon"] = h
            r["target_end_date"] = ted
            tests.append(r)
    test = pd.concat(tests, ignore_index=True)
    dq = fit_predict(train, test, **kw)
    scale = test["location"].map(pop).to_numpy()[:, None] / 1e5
    counts = np.maximum((np.exp(test["lr0"].to_numpy()[:, None] + dq) - EPS) * scale, 0)
    out = []
    for i, r in test.reset_index(drop=True).iterrows():
        for q, v in zip(QUANTILES, counts[i]):
            out.append(dict(location=r["location"], horizon=int(r["horizon"]),
                            target_end_date=r["target_end_date"].date().isoformat(),
                            output_type_id=q, value=float(v)))
    return pd.DataFrame(out)
