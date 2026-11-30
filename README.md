# Charlotte next-day maximum-temperature prediction

**Question:** How accurately can we predict Charlotte, North Carolina's next-day maximum temperature (°F) using the preceding seven days of recorded weather and the known target calendar date? Each example is one target day; this is a regression task. This is a retrospective comparison, not an operational forecast or a causal analysis.

## Data and measurement

[`loaddata.csv`](loaddata.csv) contains daily Charlotte weather observations from January 1, 2021 through October 26, 2026, compiled from [Weather Underground monthly history](https://www.wunderground.com/history/monthly/us/nc/charlotte/date/2021-1). The CSV has 2,156 rows. Thirty-one repeated dates in August 2023 are exact duplicate rows, so the analysis keeps one copy of each. After deduplication there are 2,125 consecutive daily observations. The original CSV is never changed.

The prediction target is the recorded daily high in °F. For a target date, weather features use only days 1–7 before it: high and low temperature, high and low dew point, humidity, maximum wind, pressure, and precipitation. Sine and cosine of the target date provide a known seasonal cue. The source uses `T` for trace precipitation; the analysis represents it as 0.001 inch for a numeric input. The data audit flags one dew-point low below −20°F and two maximum winds above 75 mph. For modeling only, each is replaced by the preceding day's value; no future value is used for this correction, and the source CSV stays unchanged. Four precipitation values over 5 inches are flagged and retained pending source verification. On August 8, 2024, the CSV reports 11.3 inches, whereas the [National Weather Service's Charlotte station record](https://forecast.weather.gov/product.php?format=txt&glossary=0&issuedby=CLT&product=CF6&site=CAR&version=24) reports 4.24 inches; the station and aggregation basis may differ, so this comparison does not justify overwriting the CSV. This compiled location-level series may not represent conditions across all of Charlotte, and the data does not establish causal effects.

## Run the analysis

Use Python 3.10 or later from the repository directory:

```bash
python -m pip install -r requirements.txt
python weather_analysis.py
```

The script works from any current directory; by default it reads the CSV beside the script and writes `artifacts/` beside it. You can supply `--data path/to/file.csv` and `--output-dir path/to/folder`. [`Project3.ipynb`](Project3.ipynb) is the interactive version and calls the same code. Earlier rain experiments are available in Git history, but rain classification is outside the current project scope.

To open the notebook in JupyterLab, install `requirements-notebook.txt` and run `python -m jupyterlab` from the repository directory.

## Modeling and validation

Targets through December 31, 2025 are the training period. Targets dated January 1 through October 26, 2026 form the untouched holdout. All feature values are dated before their target. Five chronological training-period validation folds, each with a seven-day gap, compare a persistence baseline (tomorrow's high equals today's high), scaled linear regression, scaled Ridge regression, and a random forest on identical examples. Ridge tuning uses inner chronological folds; the scaler is fit inside each inner fold. Model selection uses mean validation MAE **before** evaluating 2026. The 2026 comparison also reports RMSE and R².

Linear regression tests a transparent additive relationship, Ridge shrinks unstable coefficients among correlated seven-day lags, and the random forest allows nonlinear interactions. The forest is limited to depth 8 and at least 10 examples per leaf to reduce fitting noise. The [cross-validation table](artifacts/cross_validation.csv) selected Ridge by mean MAE (4.485°F versus 5.126°F for persistence). On the 299-day [2026 holdout](artifacts/model_comparison.csv), Ridge MAE was 4.446°F versus 5.334°F for persistence. The slight holdout advantage of linear regression was observed only after the selection was fixed; it did not determine the preferred model.

The script produces a data audit, validation and holdout tables, holdout predictions, [error comparisons by season and weather condition](artifacts/error_groups.csv), feature permutation importance, four exploratory figures based only on training years, and an evaluation figure. These outputs appear in `artifacts/` after a run. Permutation importance is descriptive and can understate the importance of correlated lag features. Ridge's error is larger on winter and spring days and on sharp day-to-day temperature changes; it is also worse than persistence for the 63 holdout days at or above 90°F. These limits matter before considering any real-world use.
