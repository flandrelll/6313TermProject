#%%
# Imports and data loading
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR
s = 24
lags = 336

df = pd.read_csv(
    DATA_DIR / "DE_LU_electricity_weather_cleaned.csv",
    index_col="utc_timestamp", parse_dates=True
).sort_index().asfreq("h")
assert df.notna().all().all(), "Missing values detected"

#%%
# Dataset descriptive statistics
print("Dataset shape:", df.shape)
print("Start:", df.index.min())
print("End:", df.index.max())
print("\nMissing values:")
print(df.isna().sum())
print("\nDescriptive statistics:")
print(df.describe().round(4).to_string())

#%%
# Chronological train/test split
y = df["DE_LU_price_day_ahead"]
split = int(len(df) * 0.8)
train = y.iloc[:split]
test = y.iloc[split:]
print("Training observations:", len(train))
print("Testing observations:", len(test))

#%%
# Time series visualization
plt.figure(figsize=(14, 5))
plt.plot(train.index, train, label="Training", linewidth=0.7)
plt.plot(test.index, test, label="Testing", linewidth=0.7)
plt.axvline(test.index[0], color="black", linestyle="--", label="Split")
plt.title("Germany-Luxembourg Day-Ahead Electricity Price")
plt.xlabel("Time (UTC)")
plt.ylabel("Electricity Price (EUR/MWh)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

#%%
# Pearson correlation matrix (training data only)
correlation_data = df.iloc[:split].rename(columns={
    "DE_LU_price_day_ahead": "Price",
    "DE_LU_load_actual_entsoe_transparency": "Load",
    "DE_LU_wind_generation_actual": "Wind",
    "DE_LU_solar_generation_actual": "Solar",
    "temperature": "Temperature"
})
correlation_matrix = correlation_data.corr(method="pearson")
print("\nPearson correlation matrix:")
print(correlation_matrix.round(4))
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, square=True)
plt.title("Pearson Correlation Matrix - Training Data")
plt.tight_layout()
plt.show()

#%%
# Expanding mean and variance (cumulative statistics)
def plot_rolling_statistics(series, title):
    rolling_mean = series.expanding().mean()
    rolling_var = series.expanding().var(ddof=0)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(rolling_mean.index, rolling_mean, label="Expanding mean")
    axes[1].plot(rolling_var.index, rolling_var, label="Expanding variance")
    axes[0].set_ylabel("Mean")
    axes[1].set_ylabel("Variance")
    axes[1].set_xlabel("Time (UTC)")
    for ax in axes:
        ax.legend()
        ax.grid()
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

plot_rolling_statistics(train, "Expanding Mean and Variance - Original Price")

#%%
# ADF and KPSS tests
def stationarity_test(series):
    series = series.dropna()
    adf_result = adfuller(series)
    kpss_result = kpss(series, regression="c", nlags="auto")
    return {
        "ADF Statistic": adf_result[0],
        "ADF p-value": adf_result[1],
        "KPSS Statistic": kpss_result[0],
        "KPSS p-value": kpss_result[1],
        "Variance": np.var(series)
    }

print("\nOriginal training series stationarity:")
print(pd.Series(stationarity_test(train)).to_string())

#%%
# Manual ACF function (same estimator as the original code)
def ACF(y, lags, title):
    y = np.asarray(y, dtype=float)
    T = len(y)
    centered = y - np.mean(y)
    denominator = np.dot(centered, centered)
    acf_values = np.array([
        np.dot(centered[tau:], centered[:T-tau]) / denominator
        for tau in range(lags + 1)
    ])
    acf_plot = np.concatenate((acf_values[1:][::-1], acf_values))
    tau_plot = np.arange(-lags, lags + 1)
    bound = 1.96 / np.sqrt(T)
    plt.figure(figsize=(12, 5))
    plt.axhspan(-bound, bound, color="blue", alpha=0.2,
                label="Approximate white-noise bounds")
    plt.stem(tau_plot, acf_plot)
    plt.xlabel("Lag (Hours)")
    plt.ylabel("ACF")
    plt.title(title)
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()
    return acf_values

acf_price = ACF(train, lags, "ACF of Original Training Price")

plt.figure(figsize=(12, 5))
plot_pacf(train, lags=lags, method="ywm", ax=plt.gca())
plt.title("PACF of Original Training Price")
plt.xlabel("Lag (Hours)")
plt.grid()
plt.tight_layout()
plt.show()

#%%
# Regular and seasonal differencing
train_diff = train.diff().dropna()
train_seasonal_diff = train.diff(s).dropna()
train_combined_diff = train.diff(s).diff().dropna()
series_dict = {
    "Original": train,
    "First Difference": train_diff,
    "Seasonal Difference": train_seasonal_diff,
    "Combined Difference": train_combined_diff
}
stationarity_table = pd.DataFrame({
    name: stationarity_test(series)
    for name, series in series_dict.items()
}).T
print("\nStationarity comparison:")
print(stationarity_table.to_string())

#%%
# Expanding statistics after differencing
for name, series in list(series_dict.items())[1:]:
    plot_rolling_statistics(series, f"Expanding Mean and Variance - {name}")

#%%
# ACF and PACF after differencing
fig, axes = plt.subplots(3, 2, figsize=(15, 10))
for i, (name, series) in enumerate(list(series_dict.items())[1:]):
    plot_acf(series, lags=168, fft=True, ax=axes[i, 0])
    plot_pacf(series, lags=168, method="ywm", ax=axes[i, 1])
    axes[i, 0].set_title(f"ACF - {name}")
    axes[i, 1].set_title(f"PACF - {name}")
    for ax in axes[i]:
        ax.set_xlabel("Lag (Hours)")
        ax.grid()
plt.tight_layout()
plt.show()

#%%
# STL decomposition (additive, daily seasonality)
# Additive decomposition allows zero and negative electricity prices.
res = STL(train, period=s).fit()
fig = res.plot()
fig.set_size_inches(13, 9)
fig.suptitle("STL Decomposition - Training Price (Period = 24)")
plt.tight_layout()
plt.show()

#%%
# Strength of trend and seasonality
F_T = max(0, 1 - np.var(res.resid) / np.var(res.trend + res.resid))
F_S = max(0, 1 - np.var(res.resid) / np.var(res.seasonal + res.resid))
print("\nStrength of trend:", round(F_T, 4))
print("Strength of seasonality:", round(F_S, 4))
print("Nonpositive training prices:", int((train <= 0).sum()))

#%%
# Seasonally adjusted data
seasonal_adj = train - res.seasonal
plt.figure(figsize=(14, 5))
plt.plot(train.index, train, label="Original Price", alpha=0.6, linewidth=0.7)
plt.plot(seasonal_adj.index, seasonal_adj, label="Seasonally Adjusted Price", linewidth=0.7)
plt.title("Original vs Seasonally Adjusted Training Price")
plt.xlabel("Time (UTC)")
plt.ylabel("Electricity Price (EUR/MWh)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()


#%%
# Shifted multiplicative STL: compare on the original price scale
shift = 1.0 - float(train.min())
log_res = STL(np.log(train + shift), period=s).fit()
reconstructions = {
    "Additive": res.trend + res.seasonal,
    "Shifted multiplicative": np.exp(log_res.trend + log_res.seasonal) - shift
}
print("\nShift:", shift)
for name, reconstructed in reconstructions.items():
    error = train - reconstructed
    mse = np.mean(error ** 2)
    print(name, "MSE:", round(mse, 4), "RMSE:", round(np.sqrt(mse), 4),
          "MAE:", round(np.mean(np.abs(error)), 4))
