# flusight-growthmodels

Weekly forecasts of laboratory-confirmed influenza hospital admissions for the
CDC FluSight 2026–27 forecasting challenge.

**Model ID:** `AAdeoye-GrowthModels`
**Author:** Adekunle Adeoye (independent researcher; M.S. Mathematics, Georgia State University)

## Method

For each location (US, states, DC, PR), the model fits three phenomenological
growth models to the most recent 10 weeks of NHSN admissions:

- generalized logistic growth model (GLM)
- Richards model
- Gompertz model

The season-to-date cumulative count before the window is held fixed as the
initial condition. Uncertainty comes from a negative binomial parametric
bootstrap: resample, refit, and simulate forward. The three models' samples are
pooled with equal weight, and the 23 FluSight quantiles are taken from the
pooled distribution.

The approach follows the phenomenological forecasting framework of Chowell and
colleagues (the GrowthPredict and QuantDiffForecast toolboxes). The code in this
repository is an independent Python implementation.

## Run

```bash
pip install numpy scipy pandas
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

## Known limitations (v1.0)

- Locations are modelled independently.
- No backfill adjustment.
- Lower prediction intervals can be wide where bootstrap refits imply an early peak.
- Calibration window and error structure have not yet been tuned by
  retrospective evaluation. That evaluation is in progress.

## License

Code: MIT. Forecast outputs: CC-BY-4.0.
