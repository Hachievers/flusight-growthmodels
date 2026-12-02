"""Build a FluSight hub submission (weekly incident flu hospital admissions)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .models import MODEL_NAMES, bootstrap_forecast

QUANTILES = [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
             0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
TARGET = "wk inc flu hosp"
HORIZONS = [-1, 0, 1, 2, 3]


def next_saturday(d: dt.date) -> dt.date:
    return d + dt.timedelta(days=(5 - d.weekday()) % 7)


def baseline_samples(y: np.ndarray, steps: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Fallback: flat forecast with random-walk spread on log scale."""
    ly = np.log1p(y)
    d = np.diff(ly)
    d = np.concatenate([d, -d]) if len(d) else np.array([0.0])
    last = ly[-1]
    out = np.empty((n, steps))
    for h in range(steps):
        draws = rng.choice(d, size=(n, h + 1)).sum(axis=1)
        out[:, h] = np.expm1(last + draws)
    return np.maximum(out, 0.0)


def location_samples(y: np.ndarray, steps: int, error: str, n_boot: int,
                     rng: np.random.Generator, c0: float) -> tuple[np.ndarray, list[str]]:
    """Equal-weight mixture of the three growth models' bootstrap samples."""
    pieces, used = [], []
    y_fit = np.maximum(y.astype(float), 0.5)
    for m in MODEL_NAMES:
        s = bootstrap_forecast(m, y_fit, steps, error, n_boot, rng, c0)
        if s is not None:
            # thin/expand to n_boot rows so models carry equal weight
            idx = rng.choice(len(s), size=n_boot, replace=len(s) < n_boot)
            pieces.append(s[idx])
            used.append(m)
    if not pieces:
        return baseline_samples(y, steps, n_boot * 3, rng), ["baseline"]
    ens = np.vstack(pieces)
    # v1.1: pool the growth-model ensemble 50/50 with a flat log-scale baseline.
    # Retrospective evaluation (2025-26 season) showed the growth models alone
    # fail near the epidemic peak; the hybrid kept accuracy near the baseline
    # overall and improved interval coverage.
    base = baseline_samples(y, steps, len(ens), rng)
    return np.vstack([ens, base]), used + ["baseline"]


def build_submission(target_csv: str, reference_date: dt.date, window: int = 10,
                     error: str = "normal", n_boot: int = 60, seed: int = 20261202,
                     locations: list[str] | None = None, season_start: str = "2026-08-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(target_csv, dtype={"location": str}, parse_dates=["date"])
    df = df.dropna(subset=["value"])
    rng = np.random.default_rng(seed)
    rows, log = [], []
    locs = locations or sorted(df["location"].unique(), key=lambda x: (x != "US", x))
    for loc in locs:
        s = df[df.location == loc].sort_values("date")
        if len(s) < window:
            continue
        last_date = s["date"].iloc[-1].date()
        season = s[s["date"] >= pd.Timestamp(season_start)]
        vals = season["value"].to_numpy()
        if len(vals) < window:
            continue
        y = vals[-window:]
        c0 = float(vals[:-window].sum())
        end_dates = [reference_date + dt.timedelta(weeks=h) for h in HORIZONS]
        steps_needed = [(e - last_date).days // 7 for e in end_dates]
        max_steps = max(steps_needed)
        sims, used = location_samples(y, max_steps, error, n_boot, rng, c0)
        log.append({"location": loc, "last_obs": last_date, "last_value": y[-1], "models": "+".join(used)})
        for h, e, k in zip(HORIZONS, end_dates, steps_needed):
            if k <= 0:
                continue  # already observed; hub does not need it
            qs = np.quantile(sims[:, k - 1], QUANTILES)
            qs = np.maximum.accumulate(np.maximum(qs, 0.0))
            for q, v in zip(QUANTILES, qs):
                rows.append({"reference_date": reference_date.isoformat(), "target": TARGET,
                             "horizon": h, "target_end_date": e.isoformat(), "location": loc,
                             "output_type": "quantile", "output_type_id": q, "value": round(float(v), 2)})
    return pd.DataFrame(rows), pd.DataFrame(log)
