# Crop yield model evaluation

## Executive summary

Across 100 held-out plots the fitted model has a mean absolute error of 0.3607 t/ha and an RMSE of 0.4633 t/ha. Predicting the training mean for every plot gives an RMSE of 0.9832 t/ha. The model recovers much of the structured variation in the synthetic yields while missing some individual plots by more than a tonne per hectare.

## Dataset and preparation

There are 400 independent synthetic plot-season records. Rainfall and irrigation are seasonal water depth in mm. Temperature is the seasonal average in °C. Soil pH is unitless. Nitrogen, phosphorus and potassium are seasonal inputs in kg/ha. Yield ranges from 2.252 to 7.388 t/ha. Yield combines a nutrient and weather response with noise, including a mild penalty at unusually high rainfall and away from the central pH range.

The loader checks one unique plot ID per row and finite numeric values inside the declared domain bounds. Inputs are sorted by ID, shuffled with seed 593 and split into 300 training and 100 test plots. IDs and targets are excluded from the feature matrix. Training-only means and population standard deviations transform both sets. Zero-spread columns use a scale of one.

## Multiple linear regression

On standardized inputs, solve (XᵀX + 0.01nI)w = Xᵀ(y − mean training yield), with n training observations. The intercept is the training mean because the input columns are centered. The diagonal penalty stabilizes correlated inputs. Gaussian elimination uses partial pivoting and a small-pivot guard. Predictions are unconstrained. The test set supplies neither coefficients nor scaling parameters.

## Held-out errors

| Measure | Value | Meaning |
| --- | --- | --- |
| MAE (t/ha) | 0.3607 | Mean absolute prediction error |
| MSE ((t/ha)²) | 0.2146 | Mean squared prediction error |
| RMSE (t/ha) | 0.4633 | Square root of MSE |
| R² | 0.7774 | One minus residual sum of squares divided by holdout total sum of squares |
| Mean signed error (t/ha) | -0.0269 | Mean prediction minus observation |
| Training-mean baseline RMSE (t/ha) | 0.9832 | Holdout error of a constant forecast |

The first three held-out IDs give a fixed inspection sample. The final row shows the largest absolute miss across the entire holdout. Values below are t/ha.

| Plot | Observed | Predicted | Predicted − observed |
| --- | --- | --- | --- |
| PLT-0004 | 6.265 | 5.415 | -0.850 |
| PLT-0005 | 6.585 | 6.554 | -0.031 |
| PLT-0010 | 5.060 | 4.825 | -0.235 |
| PLT-0321 | 3.475 | 4.736 | 1.261 |

## Interpretation

| Input | Yield change (t/ha) per input unit |
| --- | --- |
| rainfall_mm | 0.00344 |
| avg_temperature_c | -0.13747 |
| soil_ph | 0.01208 |
| nitrogen_kg_ha | 0.01490 |
| phosphorus_kg_ha | 0.00733 |
| potassium_kg_ha | 0.00506 |
| irrigation_mm | 0.00422 |

Each slope holds the other modeled inputs fixed. Within this sample, water and nutrient inputs have positive fitted slopes and higher temperature has a negative slope. The near-flat linear pH coefficient misses the two-sided penalty in the synthetic response. The mean signed error is small even though the model overpredicts PLT-0321 by more than 1 t/ha. Opposite errors can cancel in the mean.

## Limits and next test

A random holdout from the same synthetic regime measures interpolation. It cannot establish accuracy for another crop, geography or growing season. Test a centered quadratic pH term and a rainfall saturation term using training-only validation. For field use, collect plot and season groups, reserve entire seasons for testing and check whether predictors such as total seasonal rainfall are available by the intended forecast date.
