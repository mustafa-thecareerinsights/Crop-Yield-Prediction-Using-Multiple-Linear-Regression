# Crop Yield Prediction Using Multiple Linear Regression

Afshar Murtuja · Junior Data Scientist · GitHub `afshar000`

This model estimates one season's grain yield for a synthetic field plot from its water, temperature and nutrient profile. The test set measures prediction error in tonnes per hectare.

## Objectives and scope

Fit an interpretable multiple linear regression, compare held-out errors against a training-mean benchmark and inspect individual residuals.

## Working material

Each independent plot has seasonal rainfall and irrigation in mm, mean temperature in °C, soil pH, nitrogen, phosphorus and potassium inputs in kg/ha and harvested yield in t/ha. The plot ID identifies the observation. Seasonal features are assumed available at prediction time.

## Method

Shuffle plot IDs with a fixed seed and hold out one quarter. Center and scale inputs using training data. Fit a lightly penalized linear equation, then measure absolute error, squared error, root mean squared error and the coefficient of determination (R²) relative to the holdout mean.

## Files

- [README.md](README.md) — Problem, feature units and reproduction instructions.
- [synthetic_crop_data.csv](synthetic_crop_data.csv) — Synthetic field-season observations and yield targets.
- [crop_yield_model.py](crop_yield_model.py) — Standard-library ridge regression, held-out predictions and evaluation.
- [model_evaluation_report.md](model_evaluation_report.md) — Error analysis, coefficient interpretation and modeling limits.

## Run or review

From this folder, run the following command with Python 3.9 or later. Results are written to standard output.

```sh
python3 crop_yield_model.py
```

Add `--detail` to include every held-out ID and prediction. To review another extract with the same schema, pass its relative path as the positional argument. Invalid input stops the run with a diagnostic and exit code 2.

## Assumptions and limitations

Plots represent one illustrative crop under a common seasonal regime. The data include noise and mild nonlinear responses. Coordinates, soil texture, genotype, season identity and within-season weather are unavailable.
