"""Phenomenological growth models for short-term epidemic forecasting.

Implements three cumulative-incidence growth models that are standard in
short-term outbreak forecasting (see Chowell et al., GrowthPredict and
QuantDiffForecast toolboxes, for the reference MATLAB implementations):

* GLM  - generalized logistic growth model: dC/dt = r * C**p * (1 - C/K)
* RIC  - Richards model:                    dC/dt = r * C * (1 - (C/K)**a)
* GOM  - Gompertz model:                    dC/dt = r * C * exp(-b * t)

Each model is fitted to weekly incidence over a calibration window by
nonlinear least squares, after which uncertainty is propagated with a
parametric bootstrap under a chosen error structure (Normal, Poisson or
negative binomial). This file is an independent Python implementation written
for the FluSight 2026-27 season; it is not a port of the MATLAB code.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

MODEL_NAMES = ("GLM", "RIC", "GOM")


# ---------------------------------------------------------------------------
# Cumulative-incidence curves
# ---------------------------------------------------------------------------

def _glm_cum(t: np.ndarray, r: float, p: float, K: float, C0: float) -> np.ndarray:
    """Generalized logistic model; no closed form for general p, so integrate."""

    def rhs(_t, c):
        c = np.maximum(c, 1e-9)
        return r * c**p * (1.0 - c / K)

    sol = solve_ivp(rhs, (0.0, float(t[-1])), [C0], t_eval=t, rtol=1e-6, atol=1e-6)
    if not sol.success or sol.y.shape[1] != len(t):
        return np.full_like(t, np.nan, dtype=float)
    return sol.y[0]


def _richards_cum(t: np.ndarray, r: float, a: float, K: float, C0: float) -> np.ndarray:
    """Closed-form Richards curve with C(0) = C0."""
    q = (K / C0) ** a - 1.0
    return K / (1.0 + q * np.exp(-r * a * t)) ** (1.0 / a)


def _gompertz_cum(t: np.ndarray, r: float, b: float, C0: float) -> np.ndarray:
    """Closed-form Gompertz curve, dC/dt = r C exp(-b t)."""
    return C0 * np.exp((r / b) * (1.0 - np.exp(-b * t)))


@dataclass
class FitResult:
    model: str
    params: np.ndarray
    window_t: np.ndarray       # time index of calibration weeks (0..n-1)
    fitted_inc: np.ndarray     # fitted weekly incidence over the window
    success: bool


def _inc_from_cum(cum_fn, params, t_full):  # noqa: D401
    """Weekly incidence = first difference of cumulative curve on a grid that
    starts one week before the first calibration week."""
    grid = np.concatenate([[0.0], t_full + 1.0])
    cum = cum_fn(grid, *params)
    return np.diff(cum)


def _model_spec(model: str, y: np.ndarray, c0: float):
    """Return (cum_fn, x0, lower, upper).

    c0 is the observed cumulative incidence before the calibration window
    (season-to-date), held fixed so the curve is anchored to the data.
    """
    c0 = max(float(c0), 1.0)
    total = float(np.sum(y))
    kmax = 50.0 * (total + c0)
    # Final size must exceed season-to-date cumulative incidence plus one more
    # week at the latest observed level (rules out an instant end to the wave).
    kmin = total + c0 + max(float(y[-1]), 1.0)
    if model == "GLM":
        fn = lambda t, r, p, K: _glm_cum(t, r, p, K, c0)
        return fn, np.array([0.5, 0.9, 3.0 * (total + c0) + kmin]), \
            np.array([1e-4, 0.0, kmin]), np.array([10.0, 1.0, kmax])
    if model == "RIC":
        fn = lambda t, r, a, K: _richards_cum(t, r, a, K, c0)
        return fn, np.array([0.3, 1.0, 3.0 * (total + c0) + kmin]), \
            np.array([1e-4, 0.05, kmin]), np.array([10.0, 20.0, kmax])
    if model == "GOM":
        fn = lambda t, r, b: _gompertz_cum(t, r, b, c0)
        return fn, np.array([0.3, 0.1]), np.array([1e-4, 1e-4]), np.array([10.0, 5.0])
    raise ValueError(model)


def fit_model(model: str, y: np.ndarray, c0: float) -> FitResult:
    """Fit a growth model to weekly incidence y (length n) by least squares."""
    y = np.asarray(y, dtype=float)
    t = np.arange(len(y), dtype=float)
    cum_fn, x0, lo, hi = _model_spec(model, y, c0)
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)

    def resid(theta):
        inc = _inc_from_cum(cum_fn, theta, t)
        if not np.all(np.isfinite(inc)):
            return np.full_like(y, 1e6)
        return inc - y

    try:
        res = least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=400)
        fitted = _inc_from_cum(cum_fn, res.x, t)
        ok = bool(res.success) and np.all(np.isfinite(fitted))
        return FitResult(model, res.x, t, fitted, ok)
    except Exception:  # noqa: BLE001 - any numerical failure counts as a failed fit
        return FitResult(model, x0, t, np.full_like(y, np.nan), False)


def project(model: str, params: np.ndarray, n_window: int, steps: int, c0: float) -> np.ndarray:
    """Weekly incidence for the `steps` weeks after the calibration window."""
    cum_fn, *_ = _model_spec(model, np.ones(n_window), c0)
    t_all = np.arange(n_window + steps, dtype=float)
    inc = _inc_from_cum(cum_fn, params, t_all)
    return inc[n_window:]


# ---------------------------------------------------------------------------
# Error structures and parametric bootstrap
# ---------------------------------------------------------------------------

def simulate_obs(mean: np.ndarray, error: str, rng: np.random.Generator,
                 sigma: float | None = None, nb_k: float | None = None) -> np.ndarray:
    mean = np.maximum(mean, 0.0)
    if error == "poisson":
        return rng.poisson(mean).astype(float)
    if error == "negbin":
        k = nb_k if nb_k else 10.0
        p = k / (k + np.maximum(mean, 1e-9))
        return rng.negative_binomial(k, p).astype(float)
    if error == "normal":
        s = sigma if sigma is not None else np.sqrt(np.maximum(mean, 1.0))
        return np.maximum(mean + rng.normal(0.0, s, size=mean.shape), 0.0)
    raise ValueError(error)


def estimate_nb_k(y: np.ndarray, fitted: np.ndarray) -> float:
    """Method-of-moments NB size from residuals; bounded for stability."""
    resid2 = (y - fitted) ** 2
    excess = np.sum(resid2 - fitted)
    denom = np.sum(fitted**2)
    if excess <= 0 or denom <= 0:
        return 1e3
    return float(np.clip(denom / excess, 1.0, 1e3))


LEVEL_ANCHOR = True  # rescale projections so the fit passes through the last observation


def bootstrap_forecast(model: str, y: np.ndarray, steps: int, error: str,
                       n_boot: int, rng: np.random.Generator, c0: float,
                       anchor: bool | None = None) -> np.ndarray | None:
    """Return an (n_boot, steps) array of simulated future weekly incidence.

    If `anchor` is true, each projected trajectory is multiplied by the ratio
    of the last observed value to the last fitted value (bounded to [0.5, 2]),
    so that forecasts start from the most recent observed level.
    """
    anchor = LEVEL_ANCHOR if anchor is None else anchor
    base = fit_model(model, y, c0)
    if not base.success:
        return None
    sigma = float(np.std(y - base.fitted_inc, ddof=len(base.params))) if len(y) > len(base.params) else None
    nb_k = estimate_nb_k(y, base.fitted_inc)
    sims = []
    for _ in range(n_boot):
        y_star = simulate_obs(base.fitted_inc, error, rng, sigma=sigma, nb_k=nb_k)
        f = fit_model(model, y_star, c0)
        if not f.success:
            continue
        mu = project(model, f.params, len(y), steps, c0)
        if not np.all(np.isfinite(mu)):
            continue
        if anchor and f.fitted_inc[-1] > 0:
            mu = mu * float(np.clip(y[-1] / f.fitted_inc[-1], 0.5, 2.0))
        sims.append(simulate_obs(mu, error, rng, sigma=sigma, nb_k=nb_k))
    if len(sims) < max(10, n_boot // 4):
        return None
    return np.vstack(sims)
