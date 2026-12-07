#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.stattools import acf, pacf
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_squared_error

# Load dataset
df = pd.read_csv(
    "DE_LU_electricity_weather_cleaned.csv",
    index_col="utc_timestamp",
    parse_dates=True
)

df = df.asfreq("h")

assert df.notna().all().all(), "Missing values detected"

# Select target variable
y = df["DE_LU_price_day_ahead"]

# Train/test split
split = int(len(y) * 0.8)

train = y.iloc[:split]
test = y.iloc[split:]

h = len(test)

print("Train:", train.shape)
print("Test:", test.shape)
#%%
# Stationarity Tests

adf_result = adfuller(train)

kpss_result = kpss(
    train,
    regression="c",
    nlags="auto"
)

print("\nADF Test")
print("Statistic:", round(adf_result[0], 4))
print("p-value:", adf_result[1])

print("\nKPSS Test")
print("Statistic:", round(kpss_result[0], 4))
print("p-value:", kpss_result[1])
#%%
# ACF and PACF of Original Training Series

lags = 168

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

plot_acf(
    train,
    lags=lags,
    ax=axes[0]
)

plot_pacf(
    train,
    lags=lags,
    method="ywm",
    ax=axes[1]
)

axes[0].set_title("ACF of Original Training Series")
axes[1].set_title("PACF of Original Training Series")

for ax in axes:
    ax.set_xlabel("Lag (Hours)")
    ax.grid()

plt.tight_layout()
plt.show()

#%%
# Regular and Seasonal Differencing

s = 24

train_diff = train.diff().dropna()

train_seasonal_diff = train.diff(s).dropna()

train_combined_diff = train.diff(s).diff().dropna()

series_dict = {
    "Original": train,
    "First Difference": train_diff,
    "Seasonal Difference": train_seasonal_diff,
    "Combined Difference": train_combined_diff
}

#%%
# Stationarity Comparison

stationarity_results = []

for name, series in series_dict.items():

    adf_result = adfuller(series)

    kpss_result = kpss(
        series,
        regression="c",
        nlags="auto"
    )

    stationarity_results.append({
        "Series": name,
        "ADF Statistic": adf_result[0],
        "ADF p-value": adf_result[1],
        "KPSS Statistic": kpss_result[0],
        "KPSS p-value": kpss_result[1],
        "Variance": np.var(series)
    })

stationarity_table = pd.DataFrame(
    stationarity_results
)

print("\nStationarity Comparison")
print(stationarity_table.to_string(index=False))

#%%
# ACF and PACF of Differenced Series

lags = 168

fig, axes = plt.subplots(
    3, 2,
    figsize=(16, 10)
)

differenced_series = {
    "First Difference": train_diff,
    "Seasonal Difference": train_seasonal_diff,
    "Combined Difference": train_combined_diff
}

for i, (name, series) in enumerate(
    differenced_series.items()
):

    plot_acf(
        series,
        lags=lags,
        ax=axes[i, 0]
    )

    plot_pacf(
        series,
        lags=lags,
        method="ywm",
        ax=axes[i, 1]
    )

    axes[i, 0].set_title(f"ACF - {name}")
    axes[i, 1].set_title(f"PACF - {name}")

    for ax in axes[i]:
        ax.set_xlabel("Lag (Hours)")
        ax.grid()

plt.tight_layout()
plt.show()

#%%
# GPAC Function

def gpac_table(acf_values, j_max=10, k_max=10):

    gpac = np.full((j_max, k_max), np.nan)

    for j in range(j_max):

        for k in range(1, k_max + 1):

            denominator = np.zeros((k, k))

            for row in range(k):
                for col in range(k):

                    lag = abs(j + row - col)
                    denominator[row, col] = acf_values[lag]

            numerator = denominator.copy()

            for row in range(k):
                numerator[row, -1] = acf_values[j + row + 1]

            det_den = np.linalg.det(denominator)
            det_num = np.linalg.det(numerator)

            if abs(det_den) > 1e-12:
                gpac[j, k - 1] = det_num / det_den

    return pd.DataFrame(
        gpac,
        index=range(j_max),
        columns=range(1, k_max + 1)
    )

#%%
# GPAC Analysis

j_max = 10
k_max = 10

gpac_series = {
    "Original": train,
    "First Difference": train_diff,
    "Seasonal Difference": train_seasonal_diff,
    "Combined Difference": train_combined_diff
}

gpac_results = {}

for name, series in gpac_series.items():

    acf_values = acf(
        series,
        nlags=j_max + k_max,
        fft=True
    )

    gpac = gpac_table(
        acf_values,
        j_max=j_max,
        k_max=k_max
    )

    gpac_results[name] = gpac

    print(f"\nGPAC Table - {name}")
    print(gpac.round(3))

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        gpac,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title(f"GPAC Table - {name}")
    plt.xlabel("k")
    plt.ylabel("j")
    plt.tight_layout()
    plt.show()

#%%
# Seasonal GPAC Analysis

s = 24
j_max = 7
k_max = 7

acf_full = acf(
    train_combined_diff,
    nlags=s * (j_max + k_max),
    fft=True
)

seasonal_acf = acf_full[::s]

gpac_seasonal = gpac_table(
    seasonal_acf,
    j_max=j_max,
    k_max=k_max
)

print("\nSeasonal GPAC Table")
print(gpac_seasonal.round(3))

plt.figure(figsize=(9, 6))

sns.heatmap(
    gpac_seasonal,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

# Highlight the near-zero row j = 1 (k = 1-5): seasonal MA(1) pattern
from matplotlib.patches import Rectangle
plt.gca().add_patch(
    Rectangle((0, 1), 5, 1, fill=False, edgecolor="red", linewidth=3)
)

plt.title("Seasonal GPAC Table (s=24)")
plt.xlabel("k")
plt.ylabel("j")
plt.tight_layout()
plt.show()

#%%
# Validation Split

val_size = len(test)

fit_train = train.iloc[:-val_size]
validation = train.iloc[-val_size:]

print("\nFit Train:", fit_train.shape)
print("Validation:", validation.shape)
print("Test:", test.shape)

#%%
# ARMA and ARIMA Model Estimation

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

arima_candidates = {
    "ARMA(2,0)": (2, 0, 0),
    "ARMA(2,1)": (2, 0, 1),
    "ARIMA(1,1,0)": (1, 1, 0),
    "ARIMA(0,1,3)": (0, 1, 3),
    "ARIMA(1,1,1)": (1, 1, 1)
}

arima_results = []
arima_models = {}

for name, order in arima_candidates.items():

    print(f"\nFitting {name}...")

    model = ARIMA(
        fit_train,
        order=order
    ).fit()

    forecast = model.forecast(len(validation))

    mse = mean_squared_error(validation, forecast)
    rmse = np.sqrt(mse)

    converged = model.mle_retvals.get("converged", False)

    arima_models[name] = model

    arima_results.append({
        "Model": name,
        "AIC": model.aic,
        "BIC": model.bic,
        "Validation MSE": mse,
        "Validation RMSE": rmse,
        "Converged": converged
    })

arima_comparison = pd.DataFrame(arima_results)

arima_comparison = arima_comparison.sort_values(
    "Validation RMSE"
)

print("\nARMA and ARIMA Model Comparison")

print(
    arima_comparison.round(4).to_string(index=False)
)

#%%
# SARIMA Model Estimation

from statsmodels.tsa.statespace.sarimax import SARIMAX

sarima_candidates = {
    "SARIMA(1,0,0)(0,1,1,24)": (
        (1, 0, 0), (0, 1, 1, 24)
    ),
    "SARIMA(2,0,0)(0,1,1,24)": (
        (2, 0, 0), (0, 1, 1, 24)
    ),
    "SARIMA(1,1,0)(0,1,1,24)": (
        (1, 1, 0), (0, 1, 1, 24)
    ),
    "SARIMA(0,1,3)(0,1,1,24)": (
        (0, 1, 3), (0, 1, 1, 24)
    ),
    "SARIMA(1,1,1)(0,1,1,24)": (
        (1, 1, 1), (0, 1, 1, 24)
    )
}

sarima_results = []
sarima_models = {}

for name, (order, seasonal_order) in sarima_candidates.items():

    print(f"\nFitting {name}...", flush=True)

    model = SARIMAX(
        fit_train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=True,
        enforce_invertibility=True
    ).fit(
        disp=False,
        maxiter=100
    )

    forecast = model.forecast(len(validation))

    mse = mean_squared_error(validation, forecast)
    rmse = np.sqrt(mse)

    converged = model.mle_retvals.get(
        "converged", False
    )

    sarima_models[name] = model

    sarima_results.append({
        "Model": name,
        "AIC": model.aic,
        "BIC": model.bic,
        "Validation MSE": mse,
        "Validation RMSE": rmse,
        "Converged": converged
    })

    print("RMSE:", round(rmse, 4))
    print("Converged:", converged)

sarima_comparison = pd.DataFrame(sarima_results)

sarima_comparison = sarima_comparison.sort_values(
    "Validation RMSE"
)

print("\nSARIMA Model Comparison")

print(
    sarima_comparison.round(4).to_string(index=False)
)

#%%
# Refit Best SARIMA Model
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error

best_sarima_order = (1, 1, 0)
best_seasonal_order = (0, 1, 1, 24)

best_sarima_model = SARIMAX(
    train,
    order=best_sarima_order,
    seasonal_order=best_seasonal_order
).fit(disp=False, maxiter=100)

print("\nBest SARIMA Model")
print(best_sarima_model.summary())

#%%
# SARIMA Test Forecast

h = len(test)

sarima_forecast = best_sarima_model.forecast(steps=h)

sarima_mse = mean_squared_error(test, sarima_forecast)
sarima_rmse = np.sqrt(sarima_mse)

print("\nSARIMA Test Performance")
print("MSE:", round(sarima_mse, 4))
print("RMSE:", round(sarima_rmse, 4))
print("Converged:", best_sarima_model.mle_retvals["converged"])

#%%
# Plot SARIMA Forecast

plt.figure(figsize=(12, 5))

plt.plot(test.index, test,
         label="Actual Price", alpha=0.7)

plt.plot(test.index, sarima_forecast,
         label="SARIMA Forecast")

plt.title("Best SARIMA Model: Actual vs Forecast")
plt.xlabel("Time")
plt.ylabel("Electricity Price (EUR/MWh)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

#%%
# Forecast Horizon Diagnostics

horizons = [24, 48, 168, 720, len(test)]

horizon_results = []

for h_step in horizons:

    actual = test.iloc[:h_step]
    predicted = sarima_forecast.iloc[:h_step]

    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)

    horizon_results.append({
        "Horizon (Hours)": h_step,
        "Horizon (Days)": h_step / 24,
        "MSE": mse,
        "RMSE": rmse
    })

horizon_df = pd.DataFrame(horizon_results)

print("\nSARIMA Forecast Horizon Comparison")
print(horizon_df.round(4).to_string(index=False))

#%%
# Final test comparison of previously selected ARMA and ARIMA orders
supplemental_results = []
for name, order in {"ARMA(2,1)": (2, 0, 1),
                    "ARIMA(1,1,0)": (1, 1, 0)}.items():
    fitted = ARIMA(train, order=order).fit()
    print(name, "Converged:", fitted.mle_retvals.get("converged", False))
    fixed = fitted.forecast(len(test)).to_numpy()
    state = fitted
    rolling = []
    for start in range(0, len(test), 24):
        actual = test.iloc[start:start + 24]
        rolling.extend(state.forecast(len(actual)).to_numpy())
        state = state.extend(actual)
    for protocol, predicted in [("Fixed", fixed), ("Rolling", np.asarray(rolling))]:
        error = test.to_numpy() - predicted
        mse = np.mean(error ** 2)
        supplemental_results.append({
            "Model": name, "Protocol": protocol, "MSE": mse,
            "RMSE": np.sqrt(mse), "MAE": np.mean(np.abs(error)),
            "Error Mean": error.mean(), "Error Variance": error.var(ddof=1)
        })
print(pd.DataFrame(supplemental_results).round(4).to_string(index=False))
