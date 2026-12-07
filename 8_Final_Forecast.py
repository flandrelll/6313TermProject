#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import lfilter
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.graphics.tsaplots import plot_acf

#%%
# Model Settings

s = 24

#%%
# Load Data

df = pd.read_csv(
    "DE_LU_electricity_weather_cleaned.csv",
    parse_dates=["utc_timestamp"],
    index_col="utc_timestamp"
)

df = df.asfreq("h")

# Input and output
u = df["DE_LU_load_actual_entsoe_transparency"]
y = df["DE_LU_price_day_ahead"]

#%%
# Train-Test Split

split = int(len(df) * 0.8)

u_train = u.iloc[:split]
u_test = u.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

h = len(y_test)

print("Training observations:", len(y_train))
print("Testing observations:", len(y_test))

#%%
# Standardization

u_mean = u_train.mean()
u_std = u_train.std()

y_mean = y_train.mean()
y_std = y_train.std()

u_standardized = (u - u_mean) / u_std
y_standardized = (y - y_mean) / y_std

#%%
# Combined Differencing

u_diff = u_standardized.diff().diff(s).dropna()
y_diff = y_standardized.diff().diff(s).dropna()

# Split transformed data
u_train_diff = u_diff.loc[u_train.index[s + 1:]]
y_train_diff = y_diff.loc[y_train.index[s + 1:]]

u_test_diff = u_diff.loc[u_test.index]

print("\nTransformed Data")
print("Training Input:", len(u_train_diff))
print("Training Output:", len(y_train_diff))
print("Testing Input:", len(u_test_diff))

print("Input Mean:", round(u_train_diff.mean(), 6))
print("Input Variance:", round(u_train_diff.var(), 6))

print("Output Mean:", round(y_train_diff.mean(), 6))
print("Output Variance:", round(y_train_diff.var(), 6))

#%%
# Final BJ-8 Model Parameters

B_final = np.array([
    0.537232
])

F_final = np.array([
    1,
    -0.126579,
    0,
    0.203593
])

D_final = np.array([
    1,
    -0.154332,
    0,
    0.085432
])

C_final = np.zeros(s + 1)
C_final[0] = 1
C_final[s] = -0.928995

print("\nFinal BJ-8 Model")

print("B:", B_final)
print("F:", F_final)
print("C:", C_final)
print("D:", D_final)

#%%
# Stability and Invertibility

stable_G = np.all(np.abs(np.roots(F_final)) < 1)
stable_H = np.all(np.abs(np.roots(D_final)) < 1)
invertible_H = np.all(np.abs(np.roots(C_final)) < 1)

print("\nModel Properties")
print("Stable G:", stable_G)
print("Stable H:", stable_H)
print("Invertible H:", invertible_H)

#%%
# Reconstruct Historical Innovations

u_hist = u_train_diff.to_numpy()
y_hist = y_train_diff.to_numpy()

# Deterministic component
v_hist = lfilter(B_final, F_final, u_hist)

# Noise component
n_hist = y_hist - v_hist

# Historical innovations
e_hist = lfilter(D_final, C_final, n_hist)

# Exclude initial transient observations
burn_in = 336
e_valid = e_hist[burn_in:]

print("\nHistorical Innovations")
print("Observations:", len(e_hist))
print("Valid Observations:", len(e_valid))
print("Mean:", round(np.mean(e_valid), 6))
print("Variance:", round(np.var(e_valid), 6))
print("MSE:", round(np.mean(e_valid ** 2), 6))

#%%
# Box-Jenkins Forecast Function

def bj_forecast(u_history, y_history, u_future,
                B, F, C, D):

    u_history = np.asarray(u_history)
    y_history = np.asarray(y_history)
    u_future = np.asarray(u_future)

    N = len(u_history)
    h = len(u_future)

    # Historical deterministic component
    v_history = lfilter(B, F, u_history)

    # Historical noise component
    n_history = y_history - v_history

    # Historical innovations
    e_history = lfilter(D, C, n_history)

    # Combine historical and future inputs
    u_full = np.concatenate([
        u_history,
        u_future
    ])

    # Set future innovations to zero
    e_full = np.concatenate([
        e_history,
        np.zeros(h)
    ])

    # Forecast deterministic component
    v_full = lfilter(B, F, u_full)

    # Forecast stochastic component
    n_full = lfilter(C, D, e_full)

    # Combine both components
    y_forecast = v_full[N:] + n_full[N:]

    return y_forecast

#%%
# Forecast on Transformed Scale

bj_diff_forecast = bj_forecast(
    u_train_diff,
    y_train_diff,
    u_test_diff,
    B_final,
    F_final,
    C_final,
    D_final
)

bj_diff_forecast = pd.Series(
    bj_diff_forecast,
    index=y_test.index,
    name="BJ Forecast"
)

print("\nTransformed Forecast")
print("Forecast Observations:", len(bj_diff_forecast))
print("Mean:", round(bj_diff_forecast.mean(), 6))
print("Variance:", round(bj_diff_forecast.var(), 6))
print("Minimum:", round(bj_diff_forecast.min(), 6))
print("Maximum:", round(bj_diff_forecast.max(), 6))

print("\nFirst 10 Forecasts")
print(bj_diff_forecast.head(10))

#%%
# Actual vs Forecast on Transformed Scale

y_test_diff = y_diff.loc[y_test.index]

plt.figure(figsize=(14, 5))

plt.plot(
    y_test_diff,
    label="Actual",
    alpha=0.6
)

plt.plot(
    bj_diff_forecast,
    label="BJ-8 Forecast",
    alpha=0.8
)

plt.title("Box-Jenkins Forecast on Transformed Scale")
plt.xlabel("Time")
plt.ylabel("Standardized and Differenced Price")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

#%%
# Inverse Combined Differencing Function

def inverse_combined_diff(forecast, history, s=24):

    history = list(np.asarray(history, dtype=float))
    predictions = []

    for w in forecast:

        z = (
            w
            + history[-1]
            + history[-s]
            - history[-(s + 1)]
        )

        predictions.append(z)
        history.append(z)

    return np.array(predictions)

#%%
# Inverse Differencing

y_train_standardized = (
    y_train - y_mean
) / y_std

bj_standardized_forecast = inverse_combined_diff(
    forecast=bj_diff_forecast,
    history=y_train_standardized,
    s=s
)

# Inverse Standardization
bj_forecast_original = (
    bj_standardized_forecast * y_std + y_mean
)

bj_forecast_original = pd.Series(
    bj_forecast_original,
    index=y_test.index,
    name="BJ-8 Forecast"
)

print("\nForecast on Original Scale")
print("Observations:", len(bj_forecast_original))
print("Mean:", round(bj_forecast_original.mean(), 4))
print("Variance:", round(bj_forecast_original.var(), 4))
print("Minimum:", round(bj_forecast_original.min(), 4))
print("Maximum:", round(bj_forecast_original.max(), 4))

print("\nFirst 10 Forecasts")
print(bj_forecast_original.head(10))

#%%
# Actual vs Forecast on Original Scale

plt.figure(figsize=(14, 5))

plt.plot(
    y_train,
    label="Training Data",
    alpha=0.5
)

plt.plot(
    y_test,
    label="Testing Data",
    alpha=0.7
)

plt.plot(
    bj_forecast_original,
    label="BJ-8 Forecast",
    color="red"
)

plt.axvline(
    y_test.index[0],
    color="black",
    linestyle="--",
    label="Train-Test Split"
)

plt.title("Electricity Price Forecast Using BJ-8")
plt.xlabel("Time")
plt.ylabel("Electricity Price (EUR/MWh)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

#%%
# Testing Data vs BJ-8 Forecast

plt.figure(figsize=(14, 5))

plt.plot(
    y_test,
    label="Actual",
    alpha=0.7
)

plt.plot(
    bj_forecast_original,
    label="BJ-8 Forecast",
    color="red"
)

plt.title("BJ-8 Forecast vs Actual Testing Data")
plt.xlabel("Time")
plt.ylabel("Electricity Price (EUR/MWh)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

#%%
# Forecast Performance

bj_error = y_test - bj_forecast_original

bj_mse = mean_squared_error(
    y_test,
    bj_forecast_original
)

bj_rmse = np.sqrt(bj_mse)

bj_mae = mean_absolute_error(
    y_test,
    bj_forecast_original
)

print("\nBJ-8 Forecast Performance")
print("Forecast Horizon:", h)
print("MSE:", round(bj_mse, 4))
print("RMSE:", round(bj_rmse, 4))
print("MAE:", round(bj_mae, 4))
print("Error Mean:", round(bj_error.mean(), 4))
print("Error Variance:", round(bj_error.var(), 4))

#%%
# Forecast Performance at Different Horizons

horizons = [24, 48, 168, 720, len(y_test)]

horizon_results = []

for horizon in horizons:

    actual = y_test.iloc[:horizon]
    predicted = bj_forecast_original.iloc[:horizon]

    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)

    horizon_results.append({
        "Horizon": horizon,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae
    })

bj_horizon_results = pd.DataFrame(horizon_results)

print("\nBJ-8 Forecast Performance by Horizon")
print(bj_horizon_results.round(4).to_string(index=False))

#%%
# 24-hour Ahead Forecast

h_short = 24

plt.figure(figsize=(12, 5))

plt.plot(
    y_test.iloc[:h_short],
    label="Actual",
    marker="o"
)

plt.plot(
    bj_forecast_original.iloc[:h_short],
    label="BJ-8 Forecast",
    marker="o"
)

plt.title("BJ-8: 24-hour Ahead Conditional Forecast")
plt.xlabel("Time")
plt.ylabel("Electricity Price (EUR/MWh)")
plt.legend()
plt.grid()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#%%
# Rolling 24-hour Conditional Forecast

def rolling_bj_forecast(horizon=24):

    predictions = []

    for start in range(0, len(y_test), horizon):

        # Forecast origin
        origin = split + start

        # End of current forecast window
        end = min(origin + horizon, len(y))

        # Available historical data
        history_index = y.index[s + 1:origin]

        u_history = u_diff.loc[history_index]
        y_history = y_diff.loc[history_index]

        # Future input
        future_index = y.index[origin:end]
        u_future = u_diff.loc[future_index]

        # Forecast on transformed scale
        diff_forecast = bj_forecast(
            u_history,
            y_history,
            u_future,
            B_final,
            F_final,
            C_final,
            D_final
        )

        # Inverse differencing
        standardized_forecast = inverse_combined_diff(
            forecast=diff_forecast,
            history=y_standardized.iloc[:origin],
            s=s
        )

        # Inverse standardization
        original_forecast = (
            standardized_forecast * y_std + y_mean
        )

        predictions.extend(original_forecast)

    return pd.Series(
        predictions,
        index=y_test.index,
        name="Rolling BJ-8 Forecast"
    )

#%%
# Generate Rolling Forecast

rolling_h = 24

bj_rolling = rolling_bj_forecast(
    horizon=rolling_h
)

rolling_error = y_test - bj_rolling

rolling_mse = mean_squared_error(
    y_test,
    bj_rolling
)

rolling_rmse = np.sqrt(rolling_mse)

rolling_mae = mean_absolute_error(
    y_test,
    bj_rolling
)

print("\nRolling BJ-8 Forecast Performance")
print("Forecast Horizon:", rolling_h)
print("Total Predictions:", len(bj_rolling))
print("MSE:", round(rolling_mse, 4))
print("RMSE:", round(rolling_rmse, 4))
print("MAE:", round(rolling_mae, 4))
print("Error Mean:", round(rolling_error.mean(), 4))
print("Error Variance:", round(rolling_error.var(), 4))

#%%
# Rolling Forecast vs Actual

plt.figure(figsize=(14, 5))

plt.plot(
    y_test,
    label="Actual",
    alpha=0.7
)

plt.plot(
    bj_rolling,
    label="Rolling BJ-8 Forecast",
    color="red",
    alpha=0.7
)

plt.title("BJ-8 Rolling 24-hour Conditional Forecast")
plt.xlabel("Time")
plt.ylabel("Electricity Price (EUR/MWh)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

#%%
# Rolling Forecast: First Week

plot_hours = 168

plt.figure(figsize=(14, 5))

plt.plot(
    y_test.iloc[:plot_hours],
    label="Actual"
)

plt.plot(
    bj_rolling.iloc[:plot_hours],
    label="Rolling BJ-8 Forecast",
    color="red"
)

plt.title("BJ-8 Rolling Forecast: First Week")
plt.xlabel("Time")
plt.ylabel("Electricity Price (EUR/MWh)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

#%%
# Fixed-Origin vs Rolling Forecast

bj_comparison = pd.DataFrame({
    "Method": [
        "Fixed-Origin BJ-8",
        "Rolling BJ-8"
    ],
    "MSE": [
        bj_mse,
        rolling_mse
    ],
    "RMSE": [
        bj_rmse,
        rolling_rmse
    ],
    "MAE": [
        bj_mae,
        rolling_mae
    ]
})

print("\nFixed-Origin vs Rolling Forecast")
print(bj_comparison.round(4).to_string(index=False))

#%%
# Fixed-Origin Model Comparison

fixed_comparison = pd.DataFrame({
    "Model": [
        "Average",
        "Naive",
        "Drift",
        "SES",
        "Holt-Winters",
        "SARIMA",
        "BJ-8"
    ],
    "MSE": [
        309.34,
        672.22,
        586.97,
        672.22,
        463.64,
        18402.7726,
        bj_mse
    ]
})

fixed_comparison["RMSE"] = np.sqrt(
    fixed_comparison["MSE"]
)

fixed_comparison = fixed_comparison.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\nFixed-Origin Model Comparison")
print(fixed_comparison.round(4).to_string(index=False))

#%%
# Fixed-Origin RMSE Comparison

plt.figure(figsize=(11, 5))

bars = plt.bar(
    fixed_comparison["Model"],
    fixed_comparison["RMSE"]
)

plt.bar_label(
    bars,
    fmt="%.2f",
    padding=3
)

plt.title("Fixed-Origin Forecast RMSE Comparison")
plt.xlabel("Model")
plt.ylabel("RMSE (EUR/MWh)")
plt.ylim(0, fixed_comparison["RMSE"].max() * 1.15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

#%%
# Rolling Baseline Forecasts

def rolling_baseline_forecast(method, horizon=24):

    predictions = []

    for start in range(0, len(y_test), horizon):

        origin = split + start
        end = min(origin + horizon, len(y))

        history = y.iloc[:origin].to_numpy()
        steps = end - origin

        if method == "Average":

            forecast = np.full(
                steps,
                np.mean(history)
            )

        elif method == "Naive":

            forecast = np.full(
                steps,
                history[-1]
            )

        elif method == "Drift":

            slope = (
                history[-1] - history[0]
            ) / (len(history) - 1)

            forecast = (
                history[-1]
                + np.arange(1, steps + 1) * slope
            )

        elif method == "Seasonal Naive":

            forecast = np.resize(
                history[-s:],
                steps
            )

        elif method == "SES":

            # Previously estimated alpha = 1
            forecast = np.full(
                steps,
                history[-1]
            )

        else:

            raise ValueError("Unknown method")

        predictions.extend(forecast)

    return pd.Series(
        predictions,
        index=y_test.index,
        name=method
    )

#%%
# Rolling Baseline Model Comparison

methods = [
    "Average",
    "Naive",
    "Drift",
    "Seasonal Naive",
    "SES"
]

rolling_predictions = {}
rolling_results = []

for method in methods:

    predicted = rolling_baseline_forecast(
        method=method,
        horizon=24
    )

    rolling_predictions[method] = predicted

    mse = mean_squared_error(y_test, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, predicted)

    rolling_results.append({
        "Model": method,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae
    })

# Add BJ-8
rolling_predictions["BJ-8"] = bj_rolling

rolling_results.append({
    "Model": "BJ-8",
    "MSE": rolling_mse,
    "RMSE": rolling_rmse,
    "MAE": rolling_mae
})

rolling_comparison = pd.DataFrame(
    rolling_results
)

rolling_comparison = rolling_comparison.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\nRolling 24-hour Model Comparison")
print(rolling_comparison.round(4).to_string(index=False))

#%%
# Rolling SARIMA Forecast

from statsmodels.tsa.statespace.sarimax import SARIMAX

sarima_model = SARIMAX(
    y_train,
    order=(1, 1, 0),
    seasonal_order=(0, 1, 1, s),
    trend="n"
)

sarima_fit = sarima_model.fit(disp=False)

sarima_predictions = []

for start in range(0, len(y_test), rolling_h):

    actual = y_test.iloc[start:start + rolling_h]
    steps = len(actual)

    # Forecast before observing the current window
    forecast = sarima_fit.forecast(steps=steps)

    sarima_predictions.extend(
        np.asarray(forecast)
    )

    # Update model state without refitting parameters
    sarima_fit = sarima_fit.extend(actual)

sarima_rolling = pd.Series(
    sarima_predictions,
    index=y_test.index,
    name="SARIMA"
)

print("\nRolling SARIMA Performance")
print("MSE:", mean_squared_error(y_test, sarima_rolling))
print("RMSE:", np.sqrt(
    mean_squared_error(y_test, sarima_rolling)
))
print("MAE:", mean_absolute_error(y_test, sarima_rolling))

#%%
# Rolling Holt-Winters Forecast

from statsmodels.tsa.holtwinters import ExponentialSmoothing

hw_model = ExponentialSmoothing(
    y_train,
    trend="add",
    seasonal="add",
    seasonal_periods=s
)

hw_fit = hw_model.fit()

alpha = hw_fit.params["smoothing_level"]
beta = hw_fit.params["smoothing_trend"]
gamma = hw_fit.params["smoothing_seasonal"]

level = float(hw_fit.level.iloc[-1])
trend = float(hw_fit.trend.iloc[-1])

seasonal = list(
    hw_fit.season.iloc[-s:].to_numpy()
)

hw_predictions = []

for start in range(0, len(y_test), rolling_h):

    actual = y_test.iloc[start:start + rolling_h]
    steps = len(actual)

    # Forecast current window
    for k in range(steps):

        forecast = (
            level
            + (k + 1) * trend
            + seasonal[k % s]
        )

        hw_predictions.append(forecast)

    # Update states
    for observed in actual:

        old_level = level
        old_trend = trend
        old_seasonal = seasonal.pop(0)

        level = (
            alpha * (observed - old_seasonal)
            + (1 - alpha) * (old_level + old_trend)
        )

        trend = (
            beta * (level - old_level)
            + (1 - beta) * old_trend
        )

        new_seasonal = (
            gamma * (observed - old_level - old_trend)
            + (1 - gamma) * old_seasonal
        )

        seasonal.append(new_seasonal)

hw_rolling = pd.Series(
    hw_predictions,
    index=y_test.index,
    name="Holt-Winters"
)

print("\nRolling Holt-Winters Performance")
print("MSE:", mean_squared_error(y_test, hw_rolling))
print("RMSE:", np.sqrt(
    mean_squared_error(y_test, hw_rolling)
))
print("MAE:", mean_absolute_error(y_test, hw_rolling))

#%%
# Final Rolling Model Comparison

rolling_predictions["SARIMA"] = sarima_rolling
rolling_predictions["Holt-Winters"] = hw_rolling

final_results = []

for model, predicted in rolling_predictions.items():

    error = y_test - predicted

    mse = mean_squared_error(y_test, predicted)

    final_results.append({
        "Model": model,
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "MAE": mean_absolute_error(y_test, predicted),
        "Error Mean": error.mean(),
        "Error Variance": error.var()
    })

final_comparison = pd.DataFrame(final_results)

final_comparison = final_comparison.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\nFinal Rolling Model Comparison")
print(final_comparison.round(4).to_string(index=False))


#%%
# Final Rolling RMSE Comparison

plt.figure(figsize=(12, 5))

bars = plt.bar(
    final_comparison["Model"],
    final_comparison["RMSE"]
)

plt.bar_label(bars, fmt="%.2f", padding=3)

plt.title("Rolling 24-hour Forecast: Model Comparison")
plt.xlabel("Model")
plt.ylabel("RMSE (EUR/MWh)")
plt.ylim(0, final_comparison["RMSE"].max() * 1.15)
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()