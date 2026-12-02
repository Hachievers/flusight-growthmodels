# flusight-growthmodels

Weekly forecasts of laboratory-confirmed influenza hospital admissions for the
CDC FluSight 2026–27 forecasting challenge.

**Author:** Adekunle Adeoye (independent researcher; M.S. Mathematics, Georgia State University)

There are two models:

| Model ID | Role | Approach |
|---|---|---|
| `AAdeoye-GBQR` | Designated model (primary) | Pooled gradient-boosted quantile regression using hospital admissions and emergency department data |
| `AAdeoye-GrowthModels` | Secondary model | Phenomenological growth-model ensemble combined with a baseline |

## Model 1: AAdeoye-GBQR

A single LightGBM quantile-regression model is trained across all locations and
past seasons (FluSight target data from February 2022). It predicts the change
in log admissions per 100,000 from the last observed week to the target week,
separately for each of the 23 quantile levels. The features describe:

- the recent hospital-admission trajectory (level and 1-, 2- and 3-week changes)
- the share of emergency department visits due to influenza (level and 1- and 2-week changes)
- the national trajectory
- distance below the season-to-date peak
- week of season
- forecast step

Pooled gradient-boosting quantile models are an established approach; several
other FluSight teams use variants of it.

### Real-time retrospective evaluation (`backtest_gbqr.py`)

For each weekly forecast date, the model saw **only the data snapshot the hub
had on the Wednesday before**. These snapshots come from the hub's
`target-data/time-series.csv` and include that week's reporting delays and
revisions. Forecasts for horizons 0–3 in all 53 jurisdictions were scored
against final values with the weighted interval score (WIS). They are compared
with the real-time FluSight baseline and ensemble for exactly the same targets.

| Season (forecast dates) | GBQR | FluSight ensemble | FluSight baseline | GBQR 95% coverage |
|---|---|---|---|---|
| 2024–25 (Nov 23 – Apr 26) | 0.78 | 0.68 | 1.00 | 82% |
| 2025–26 (Nov 22 – Apr 25) | 0.50 | 0.67 | 1.00 | 84% |

Values are mean WIS relative to the FluSight baseline; lower is better.

How to read this honestly:

- GBQR beat the baseline in both seasons.
- It beat the FluSight ensemble in 2025–26 but not in 2024–25.
- Both seasons are **retrospective**, and the model was designed after they
  happened. The real test is prospective: the weekly 2026–27 submissions, which
  CDC scores independently.
- Weak spot: around sharp national peaks (January 2025: 1.55 relative to the
  baseline).

## Model 2: AAdeoye-GrowthModels

### Method

For each location (US, states, DC, PR), the model fits three phenomenological
growth models to the most recent 10 weeks of NHSN admissions:

- generalized logistic growth model (GLM)
- Richards model
- Gompertz model

The season-to-date cumulative count before the window is held fixed as the
initial condition. Uncertainty comes from a parametric bootstrap with a normal
error structure: resample, refit, rescale each trajectory to start at the last
observed level, and simulate forward. The three models' samples are pooled with
equal weight, and then pooled 50/50 with samples from a flat log-scale
random-walk baseline (v1.1). The 23 FluSight quantiles are taken from the
combined distribution.

The approach follows the phenomenological forecasting framework of Chowell and
colleagues (the GrowthPredict and QuantDiffForecast toolboxes). The code in this
repository is an independent Python implementation.

## Run

```bash
pip install numpy scipy pandas lightgbm
# GBQR (designated model)
python run_gbqr.py --hosp <hub>/target-data/target-hospital-admissions.csv \
    --ed <hub>/target-data/target-ed-visits-prop.csv \
    --locations <hub>/auxiliary-data/locations.csv --reference-date YYYY-MM-DD
# Growth-model hybrid (secondary model)
python run_forecast.py --target-data <path>/target-data/target-hospital-admissions.csv \
    --reference-date YYYY-MM-DD   # the Saturday after the Wednesday deadline
python validate_submission.py model-output/AAdeoye-GrowthModels/YYYY-MM-DD-AAdeoye-GrowthModels.csv \
    <path>/hub-config/tasks.json
```

A full run (53 locations, 40 bootstrap replicates per model) takes about
4 minutes on a laptop.

## Weekly submission steps

1. `git pull` in your fork of `cdcepi/FluSight-forecast-hub` to get the latest
   target data (updated on Wednesdays).
2. Run the forecast for that week's reference date (the Saturday after the
   deadline).
3. Copy the CSV into `model-output/AAdeoye-GrowthModels/` in your fork.
4. Commit, push, and open a pull request before **11 PM ET Wednesday**.
5. Check that the automated validation passes on the pull request.

## Retrospective evaluation (`backtest.py`)

`backtest.py` replays the 2025–26 season. For each Saturday from November 22,
2025 to April 25, 2026, data are cut at the previous Saturday, forecasts are
made for horizons 0–3, and they are scored against final reported values with
the weighted interval score (WIS) and 50%/95% interval coverage.

Results on 11 locations (US plus 10 large states), 10-week window, normal
errors, level anchoring:

| Model | Mean WIS relative to baseline | 50% coverage | 95% coverage |
|---|---|---|---|
| Baseline (flat log-scale random walk) | 1.00 | 0.37 | 0.74 |
| Growth-model ensemble | 1.24 | 0.48 | 0.77 |
| Hybrid (ensemble + baseline, 50/50), used in v1.1 | 1.03 | 0.53 | 0.83 |

The growth models did well in the declining phase (March 2026: relative WIS
about 0.4) but badly around the sharp January peak. That is why v1.1 combines
them with the baseline.

Limitation: the evaluation uses finalized data, not the data as they were
reported at the time.

## Known limitations (v1.1)

- Locations are modelled independently.
- No backfill adjustment.
- Growth models assume a single wave and react slowly to turning points.

## License

Code: MIT. Forecast outputs: CC-BY-4.0.
