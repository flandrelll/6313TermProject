#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error

# Load cleaned dataset
df = pd.read_csv(
    "DE_LU_electricity_weather_cleaned.csv",
    index_col="utc_timestamp",
    parse_dates=True
)
df = df.asfreq("h")
assert df.notna().all().all(), "Missing values detected"

y = df["DE_LU_price_day_ahead"]

# Chronological train/test split
split = int(len(y) * 0.8)
train = y.iloc[:split]
test = y.iloc[split:]

# Model settings
h = len(test)
s = 24

print("Train:", train.shape)
print("Test:", test.shape)

#%%
# Forecast evaluation and plotting functions

def evaluate_forecast(actual, forecast):
    mse = mean_squared_error(actual, forecast)
    return mse, np.sqrt(mse)


def plot_forecast(actual, forecast, name):
    plt.figure(figsize=(12, 5))
    plt.plot(actual.index, actual, label="Actual Price", alpha=0.7)
    plt.plot(actual.index, forecast, label=f"{name} Forecast")
    plt.title(f"{name}: Actual vs Forecast")
    plt.xlabel("Time")
    plt.ylabel("Electricity Price (EUR/MWh)")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

#%%
# Average Method
avg_forecast = np.repeat(train.mean(), h)
avg_mse, avg_rmse = evaluate_forecast(test, avg_forecast)

print("\nAverage Method")
print("MSE:", round(avg_mse, 2))
print("RMSE:", round(avg_rmse, 2))
plot_forecast(test, avg_forecast, "Average Method")

#%%
# Naive Method
naive_forecast = np.repeat(train.iloc[-1], h)
naive_mse, naive_rmse = evaluate_forecast(test, naive_forecast)

print("\nNaive Method")
print("MSE:", round(naive_mse, 2))
print("RMSE:", round(naive_rmse, 2))
plot_forecast(test, naive_forecast, "Naive Method")

#%%
# Drift Method
slope = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)
steps = np.arange(1, h + 1)
drift_forecast = train.iloc[-1] + steps * slope
drift_mse, drift_rmse = evaluate_forecast(test, drift_forecast)

print("\nDrift Method")
print("MSE:", round(drift_mse, 2))
print("RMSE:", round(drift_rmse, 2))
plot_forecast(test, drift_forecast, "Drift Method")

#%%
# Simple Exponential Smoothing
ses_model = ExponentialSmoothing(
    train, trend=None, seasonal=None
).fit(optimized=True)
ses_forecast = ses_model.forecast(h)
ses_mse, ses_rmse = evaluate_forecast(test, ses_forecast)

print("\nSES Method")
print("Alpha:", round(ses_model.params["smoothing_level"], 4))
print("MSE:", round(ses_mse, 2))
print("RMSE:", round(ses_rmse, 2))
plot_forecast(test, ses_forecast, "SES Method")

#%%
# Holt-Winters Model Selection: Validation Split
fit_train = train.iloc[:-h]
validation = train.iloc[-h:]

print("\nFit Train:", fit_train.shape)
print("Validation:", validation.shape)
print("Test:", test.shape)

#%%
# Compare Holt-Winters configurations
configs = [
    ("Additive Trend", "add", False),
    ("No Trend", None, False),
    ("Damped Trend", "add", True)
]

hw_results = []

for name, trend, damped in configs:
    model = ExponentialSmoothing(
        fit_train,
        trend=trend,
        damped_trend=damped,
        seasonal="add",
        seasonal_periods=s
    ).fit(optimized=True)

    forecast = model.forecast(len(validation))
    mse, rmse = evaluate_forecast(validation, forecast)

    hw_results.append({
        "Model": name,
        "Trend": trend,
        "Damped": damped,
        "Validation MSE": mse,
        "Validation RMSE": rmse
    })

hw_comparison = pd.DataFrame(hw_results).sort_values(
    "Validation RMSE"
).reset_index(drop=True)

print("\nHolt-Winters Model Comparison")
print(hw_comparison.round(2).to_string(index=False))

#%%
# Select and refit the best Holt-Winters configuration
best_config = hw_comparison.iloc[0]
best_trend = best_config["Trend"]
best_damped = bool(best_config["Damped"])

hw_model = ExponentialSmoothing(
    train,
    trend=best_trend,
    damped_trend=best_damped,
    seasonal="add",
    seasonal_periods=s
).fit(optimized=True)

hw_forecast = hw_model.forecast(h)
hw_mse, hw_rmse = evaluate_forecast(test, hw_forecast)

print("\nBest Holt-Winters Model")
print("Configuration:", best_config["Model"])
print("Alpha:", round(hw_model.params["smoothing_level"], 4))
beta = hw_model.params.get("smoothing_trend", np.nan)
print("Beta:", "N/A" if pd.isna(beta) else round(beta, 4))
print("Gamma:", round(hw_model.params["smoothing_seasonal"], 4))
print("Test MSE:", round(hw_mse, 2))
print("Test RMSE:", round(hw_rmse, 2))

#%%
# Holt-Winters full forecast plot

plt.figure(figsize=(14, 5))

plt.plot(train.index, train,
         label="Training Data",
         color="tab:blue",
         linewidth=0.6,
         alpha=0.7)

plt.plot(test.index, hw_forecast,
         label="Holt-Winters Forecast",
         color="tab:green",
         linewidth=0.6,
         alpha=0.4)

plt.plot(test.index, test,
         label="Testing Data",
         color="tab:orange",
         linewidth=0.8,
         zorder=3)

plt.axvline(test.index[0],
            color="black",
            linestyle="--",
            label="Train/Test Split")

plt.title("Holt-Winters Fixed-Origin Forecast")
plt.xlabel("Time")
plt.ylabel("Electricity Price (EUR/MWh)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

#%%
# Forecasting Model Comparison
model_comparison = pd.DataFrame({
    "Model": ["Average", "Naive", "Drift", "SES", "Holt-Winters"],
    "Test MSE": [avg_mse, naive_mse, drift_mse, ses_mse, hw_mse],
    "Test RMSE": [avg_rmse, naive_rmse, drift_rmse, ses_rmse, hw_rmse]
}).sort_values("Test RMSE").reset_index(drop=True)

print("\nForecasting Model Comparison")
print(model_comparison.round(2).to_string(index=False))
