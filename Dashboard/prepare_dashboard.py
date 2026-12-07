#%%
import os
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

#%%
# Directory Settings

DASHBOARD_DIR = Path(__file__).resolve().parent
ROOT_DIR = DASHBOARD_DIR.parent
DATA_DIR = DASHBOARD_DIR / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)

os.chdir(ROOT_DIR)

# Disable plotting during data preparation
plt.show = lambda *args, **kwargs: plt.close("all")

#%%
# Load Historical Data

df = pd.read_csv(
    ROOT_DIR / "DE_LU_electricity_weather_cleaned.csv",
    parse_dates=["utc_timestamp"],
    index_col="utc_timestamp"
).asfreq("h")

split = int(len(df) * 0.8)

y = df["DE_LU_price_day_ahead"]

train = y.iloc[:split]
test = y.iloc[split:]

historical = df.copy()

historical["Dataset"] = np.where(
    np.arange(len(df)) < split,
    "Training",
    "Testing"
)

historical.to_csv(DATA_DIR / "historical_data.csv")

print("Historical data exported:", len(historical))

#%%
# Run Existing Baseline Models

baseline = runpy.run_path(
    str(ROOT_DIR / "3_Forcast_Project.py")
)

#%%
# Run Existing Final Forecast Models

final = runpy.run_path(
    str(ROOT_DIR / "8_Final_Forecast.py")
)

#%%
# Collect Fixed-Origin Predictions

fixed_predictions = {
    "Average": baseline["avg_forecast"],
    "Naive": baseline["naive_forecast"],
    "Drift": baseline["drift_forecast"],
    "SES": baseline["ses_forecast"],
    "Holt-Winters": baseline["hw_forecast"],
    "BJ-8": final["bj_forecast_original"]
}

#%%
# Collect Rolling Predictions

rolling_predictions = final[
    "rolling_predictions"
].copy()

#%%
# ARMA and ARIMA Predictions

orders = {
    "ARMA": (2, 0, 1),
    "ARIMA": (1, 1, 0)
}

for name, order in orders.items():

    fitted = ARIMA(train, order=order).fit()

    fixed_predictions[name] = fitted.forecast(
        len(test)
    )

    state = fitted
    predictions = []

    for start in range(0, len(test), 24):

        actual = test.iloc[start:start + 24]

        predicted = state.forecast(len(actual))

        predictions.extend(np.asarray(predicted))

        state = state.extend(actual)

    rolling_predictions[name] = np.asarray(
        predictions
    )

#%%
# Fixed-Origin SARIMA

from statsmodels.tsa.statespace.sarimax import SARIMAX

sarima_model = SARIMAX(
    train,
    order=(1, 1, 0),
    seasonal_order=(0, 1, 1, 24)
).fit(disp=False, maxiter=100)

fixed_predictions["SARIMA"] = (
    sarima_model.forecast(len(test))
)

#%%
# Build Prediction Tables

def build_prediction_table(predictions):

    result = pd.DataFrame(
        {"Actual": test.to_numpy()},
        index=test.index
    )

    for model, predicted in predictions.items():

        values = np.asarray(predicted).reshape(-1)

        assert len(values) == len(test), (
            f"Incorrect prediction length: {model}"
        )

        assert np.isfinite(values).all(), (
            f"Invalid predictions: {model}"
        )

        if isinstance(predicted, pd.Series):
            assert predicted.index.equals(test.index), (
                f"Timestamp mismatch: {model}"
            )

        result[model] = values

    return result


fixed_df = build_prediction_table(
    fixed_predictions
)

rolling_df = build_prediction_table(
    rolling_predictions
)

fixed_df.to_csv(
    DATA_DIR / "fixed_predictions.csv"
)

rolling_df.to_csv(
    DATA_DIR / "rolling_predictions.csv"
)

#%%
# Calculate Model Performance

results = []

for protocol, predictions in [
    ("Fixed-Origin", fixed_df),
    ("Rolling 24-Hour", rolling_df)
]:

    for model in predictions.columns:

        if model == "Actual":
            continue

        error = (
            predictions["Actual"]
            - predictions[model]
        )

        mse = np.mean(error ** 2)

        results.append({
            "Protocol": protocol,
            "Model": model,
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "MAE": np.mean(np.abs(error)),
            "Error Mean": error.mean(),
            "Error Variance": error.var(ddof=1)
        })

metrics = pd.DataFrame(results)

metrics = metrics.sort_values(
    ["Protocol", "RMSE"]
).reset_index(drop=True)

metrics.to_csv(
    DATA_DIR / "model_metrics.csv",
    index=False
)

#%%
# Export Summary

print("\n" + "=" * 60)
print("DASHBOARD DATA PREPARATION COMPLETE")
print("=" * 60)

print("\nHistorical observations:", len(historical))
print("Training observations:", len(train))
print("Testing observations:", len(test))

print("\nFixed-origin models:", len(fixed_predictions))
print("Rolling models:", len(rolling_predictions))

print("\nModel Performance:")
print(metrics.round(4).to_string(index=False))

print("\nExported files:")

for file in sorted(DATA_DIR.glob("*.csv")):
    print(file.name)

print("\nOutput directory:", DATA_DIR)