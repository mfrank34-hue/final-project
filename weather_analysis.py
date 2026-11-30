"""Reproducible next-day maximum-temperature analysis for Charlotte, NC.

Run from any directory with: python weather_analysis.py
Only observations dated before the target day are model inputs. The 2026
holdout is not used for fitting or model selection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
FEATURE_WEATHER = (
    "temp_high", "temp_low", "dew_high", "dew_low",
    "humidity", "max_wind", "pressure", "precip",
)
MODEL_ORDER = ("Persistence baseline", "Linear regression", "Ridge regression", "Random forest")


def load_weather(path: str | Path = ROOT / "loaddata.csv") -> tuple[pd.DataFrame, dict]:
    """Keep the source file intact; remove only confirmed exact duplicate rows."""
    raw = pd.read_csv(path)
    raw["Date"] = pd.to_datetime(raw["Date"], format="%m/%d/%Y", errors="raise")
    duplicate_dates = raw.duplicated("Date", keep=False)
    if raw.loc[duplicate_dates].duplicated().sum() != raw.duplicated("Date").sum():
        raise ValueError("Conflicting records share a date; review them before modeling")
    daily = raw.drop_duplicates().sort_values("Date").reset_index(drop=True)
    daily["temp_high"] = pd.to_numeric(daily["Temp High (°F)"], errors="coerce")
    daily["temp_low"] = pd.to_numeric(daily["Temp Low (°F)"], errors="coerce")
    dew = daily["Dew Pt High/Low"].astype(str).str.extract(r"^\s*(-?\d+)\s*°F\s*/\s*(-?\d+)\s*°F")
    daily["dew_high"] = pd.to_numeric(dew[0], errors="coerce")
    daily["dew_low"] = pd.to_numeric(dew[1], errors="coerce")
    daily["humidity"] = pd.to_numeric(daily["Humidity"].astype(str).str.replace("%", "", regex=False), errors="coerce")
    daily["max_wind"] = pd.to_numeric(daily["Max Wind"].astype(str).str.replace(" mph", "", regex=False), errors="coerce")
    daily["pressure"] = pd.to_numeric(daily["Pressure"].astype(str).str.replace(" in", "", regex=False), errors="coerce")
    # Weather Underground's T means a trace, below the 0.01-inch display precision.
    # Retain it as a small positive input; this analysis does not create a rain label.
    precipitation = daily["Precip."].astype(str).str.replace(" in", "", regex=False).str.strip()
    daily["precip"] = pd.to_numeric(precipitation.replace({"T": "0.001"}), errors="coerce")
    wind_mph = daily["max_wind"].copy()
    dew_low = daily["dew_low"].copy()
    if daily["Date"].duplicated().any():
        raise ValueError("Date deduplication failed")
    audit = {
        "raw_rows": int(len(raw)),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "unique_days": int(len(daily)),
        "first_date": str(daily["Date"].min().date()),
        "last_date": str(daily["Date"].max().date()),
        "missing_calendar_days": int(len(pd.date_range(daily["Date"].min(), daily["Date"].max())) - len(daily)),
        "missing_model_values": daily[list(FEATURE_WEATHER)].isna().sum().astype(int).to_dict(),
        "trace_precipitation_days": int(precipitation.eq("T").sum()),
        "precipitation_over_5_in_days": int(daily["precip"].gt(5).sum()),
        "precipitation_over_5_in_dates": daily.loc[daily["precip"].gt(5), "Date"].dt.strftime("%Y-%m-%d").tolist(),
        "wind_over_75_mph_days_corrected_for_model": int(wind_mph.gt(75).sum()),
        "wind_over_75_mph_dates_corrected_for_model": daily.loc[wind_mph.gt(75), "Date"].dt.strftime("%Y-%m-%d").tolist(),
        "dew_point_below_minus_20_F_days_corrected_for_model": int(dew_low.lt(-20).sum()),
        "dew_point_below_minus_20_F_dates_corrected_for_model": daily.loc[dew_low.lt(-20), "Date"].dt.strftime("%Y-%m-%d").tolist(),
    }
    # These three isolated values are implausible and have no source confirmation.
    # For modeling, replace each with the previous observed value only. This avoids
    # looking ahead across a validation or holdout boundary; the raw CSV is intact.
    daily.loc[daily["max_wind"].gt(75), "max_wind"] = np.nan
    daily.loc[daily["dew_low"].lt(-20), "dew_low"] = np.nan
    daily[["max_wind", "dew_low"]] = daily[["max_wind", "dew_low"]].ffill()
    audit["past_only_imputed_values"] = 3
    audit["missing_model_values"] = daily[list(FEATURE_WEATHER)].isna().sum().astype(int).to_dict()
    return daily, audit


def make_examples(daily: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Each row is a target date; all weather features come from prior days."""
    grid = daily.set_index("Date").reindex(pd.date_range(daily.Date.min(), daily.Date.max(), freq="D"))
    grid.index.name = "target_date"
    grid["target_high"] = grid["temp_high"]
    features = []
    for weather in FEATURE_WEATHER:
        for lag in range(1, 8):
            name = f"{weather}_lag{lag}"
            grid[name] = grid[weather].shift(lag)
            features.append(name)
    phase = 2 * np.pi * (grid.index.dayofyear.to_numpy() - 1) / 365.25
    grid["season_sin"] = np.sin(phase)
    grid["season_cos"] = np.cos(phase)
    features += ["season_sin", "season_cos"]
    examples = grid.dropna(subset=["target_high", *features]).copy()
    if examples.empty:
        raise ValueError("No complete seven-day histories with a following target day")
    return examples, features


def _scores(y_true, predictions) -> dict[str, float]:
    return {
        "MAE_F": float(mean_absolute_error(y_true, predictions)),
        "RMSE_F": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions)),
    }


def _models():
    # The scaler is *inside* GridSearchCV, so each inner time fold fits its own scaler.
    ridge = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]},
        scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=3, gap=7),
        refit=True,
    )
    return {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge regression": ridge,
        "Random forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=10,
            random_state=42, n_jobs=1,
        ),
    }


def compare_models(examples: pd.DataFrame, features: list[str]) -> dict:
    train = examples.loc[examples.index.year <= 2025]
    test = examples.loc[examples.index.year == 2026]
    if train.empty or test.empty:
        raise ValueError("Expected 2021–2025 training dates and a 2026 holdout")
    X_train, y_train = train[features], train["target_high"]
    X_test, y_test = test[features], test["target_high"]
    # Same ordered outer folds for every model, including the baseline.
    folds = list(TimeSeriesSplit(n_splits=5, gap=7).split(X_train))
    models = _models()
    cv_rows = []
    for fold_no, (fit_idx, val_idx) in enumerate(folds, 1):
        y_val = y_train.iloc[val_idx]
        baseline = X_train.iloc[val_idx]["temp_high_lag1"]
        cv_rows.append({"model": "Persistence baseline", "fold": fold_no, **_scores(y_val, baseline)})
        for name, model in models.items():
            candidate = clone(model)
            candidate.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
            prediction = candidate.predict(X_train.iloc[val_idx])
            cv_rows.append({"model": name, "fold": fold_no, **_scores(y_val, prediction)})
    cv_folds = pd.DataFrame(cv_rows)
    cv_summary = cv_folds.groupby("model")[["MAE_F", "RMSE_F", "R2"]].agg(["mean", "std"])
    cv_summary.columns = ["_".join(column) for column in cv_summary.columns]
    cv_summary = cv_summary.loc[list(MODEL_ORDER)].reset_index()
    selected = cv_summary.loc[cv_summary.model != "Persistence baseline"].sort_values("MAE_F_mean").iloc[0].model
    fitted = {}
    predictions = {"Persistence baseline": X_test["temp_high_lag1"].to_numpy()}
    for name, model in models.items():
        fitted[name] = clone(model).fit(X_train, y_train)
        predictions[name] = fitted[name].predict(X_test)
    comparison = pd.DataFrame([
        {"model": name, "n_test": len(y_test), **_scores(y_test, predictions[name])}
        for name in MODEL_ORDER
    ])
    diagnostics = test[["target_high", "temp_high_lag1", "precip_lag1"]].copy()
    diagnostics["predicted_high"] = predictions[selected]
    diagnostics["error_F"] = diagnostics["predicted_high"] - diagnostics["target_high"]
    diagnostics["absolute_error_F"] = diagnostics["error_F"].abs()
    diagnostics["baseline_absolute_error_F"] = (diagnostics["temp_high_lag1"] - diagnostics["target_high"]).abs()
    month = diagnostics.index.month
    diagnostics["season"] = np.select(
        [np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8])],
        ["Winter", "Spring", "Summer"], default="Fall",
    )
    diagnostics["previous_day_rain"] = diagnostics["precip_lag1"] > 0.001
    diagnostics["target_high_at_least_90F"] = diagnostics["target_high"] >= 90
    diagnostics["day_to_day_change_at_least_10F"] = (diagnostics["target_high"] - diagnostics["temp_high_lag1"]).abs() >= 10
    group_rows = []
    for field in ("season", "previous_day_rain", "target_high_at_least_90F", "day_to_day_change_at_least_10F"):
        for value, part in diagnostics.groupby(field, sort=True):
            group_rows.append({
                "group": field, "value": str(value), "days": len(part),
                "selected_MAE_F": part.absolute_error_F.mean(),
                "baseline_MAE_F": part.baseline_absolute_error_F.mean(),
            })
    error_groups = pd.DataFrame(group_rows)
    importance = permutation_importance(
        fitted[selected], X_test, y_test, scoring="neg_mean_absolute_error",
        n_repeats=5, random_state=42, n_jobs=1,
    )
    importance_table = pd.DataFrame({"feature": features, "MAE_increase_F": importance.importances_mean})
    importance_table = importance_table.sort_values("MAE_increase_F", ascending=False)
    return {
        "train": train, "test": test, "cv_folds": cv_folds, "cv_summary": cv_summary,
        "comparison": comparison, "selected": selected, "diagnostics": diagnostics,
        "error_groups": error_groups, "importance": importance_table, "fitted": fitted,
    }


def make_figures(daily: pd.DataFrame, examples: pd.DataFrame, result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    observed_train = daily.loc[daily.Date.dt.year <= 2025]
    train = result["train"]
    test = result["test"]
    diagnostics = result["diagnostics"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(observed_train.temp_high.dropna(), bins=np.arange(20, 106, 5), color="#4089ad", edgecolor="white")
    ax.set(xlabel="Daily maximum temperature (°F)", ylabel="Days", title="Charlotte daily highs, training years 2021–2025")
    fig.tight_layout(); fig.savefig(output_dir / "eda_high_distribution.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    groups = [observed_train.loc[observed_train.Date.dt.month == month, "temp_high"].dropna() for month in range(1, 13)]
    ax.boxplot(groups, tick_labels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], showfliers=False)
    ax.set(xlabel="Month", ylabel="Daily maximum temperature (°F)", title="Seasonal variation, training years 2021–2025")
    fig.tight_layout(); fig.savefig(output_dir / "eda_high_by_month.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(train.temp_high_lag1, train.target_high, alpha=0.17, s=14)
    ax.plot([20, 105], [20, 105], "k--", lw=1, label="Persistence baseline")
    ax.set(xlabel="Previous day's high (°F)", ylabel="Target day's high (°F)", title="Consecutive-day relationship, training years")
    ax.legend(); fig.tight_layout(); fig.savefig(output_dir / "eda_consecutive_highs.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(np.log1p(observed_train.precip.dropna()), bins=35, color="#5a9b78", edgecolor="white")
    ax.set(xlabel="log(1 + daily precipitation in inches)", ylabel="Days", title="Precipitation distribution, training years 2021–2025")
    fig.tight_layout(); fig.savefig(output_dir / "eda_precipitation.png", dpi=170); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(test.target_high, diagnostics.predicted_high, alpha=0.55, s=18)
    axes[0].plot([20, 105], [20, 105], "k--", lw=1)
    axes[0].set(xlabel="Actual 2026 high (°F)", ylabel="Predicted high (°F)", title=f"{result['selected']}: actual vs predicted")
    axes[1].hist(diagnostics.error_F, bins=25, color="#cb765a", edgecolor="white")
    axes[1].axvline(0, color="black", ls="--")
    axes[1].set(xlabel="Prediction − actual (°F)", ylabel="Days", title="2026 prediction errors")
    fig.tight_layout(); fig.savefig(output_dir / "evaluation_errors.png", dpi=170); plt.close(fig)


def run(data_path: str | Path = ROOT / "loaddata.csv", output_dir: str | Path = ROOT / "artifacts") -> dict:
    daily, audit = load_weather(data_path)
    examples, features = make_examples(daily)
    result = compare_models(examples, features)
    result["daily"], result["examples"], result["features"], result["audit"] = daily, examples, features, audit
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.Series(audit).to_json(output_dir / "data_audit.json", indent=2)
    result["cv_summary"].round(4).to_csv(output_dir / "cross_validation.csv", index=False)
    result["comparison"].round(4).to_csv(output_dir / "model_comparison.csv", index=False)
    result["error_groups"].round(4).to_csv(output_dir / "error_groups.csv", index=False)
    result["importance"].round(4).to_csv(output_dir / "feature_importance.csv", index=False)
    result["diagnostics"].round(4).to_csv(output_dir / "holdout_predictions.csv", index_label="target_date")
    make_figures(daily, examples, result, output_dir)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "loaddata.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    result = run(args.data, args.output_dir)
    print("Data audit:", result["audit"])
    print("\nChronological cross-validation (training years only):")
    print(result["cv_summary"].round(3).to_string(index=False))
    print("\n2026 holdout (selection already fixed):")
    print(result["comparison"].round(3).to_string(index=False))
    print("\nSelected by cross-validation MAE:", result["selected"])
    print("\nError groups:")
    print(result["error_groups"].round(2).to_string(index=False))
