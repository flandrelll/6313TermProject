#%%
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import acf, adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import InterpolationWarning
from scipy.optimize import least_squares

# Suppress only known stationarity-test warnings
warnings.filterwarnings("ignore", category=FutureWarning,
                        message=r"(adfuller|kpss) currently returns.*")
warnings.filterwarnings("ignore", category=InterpolationWarning)

# Load cleaned dataset
df = pd.read_csv(
    "DE_LU_electricity_weather_cleaned.csv",
    index_col="utc_timestamp",
    parse_dates=True
)

df = df.asfreq("h")

assert df.notna().all().all(), "Missing values detected"

# Define input and output variables
y = df["DE_LU_price_day_ahead"]

X = df[[
    "DE_LU_load_actual_entsoe_transparency",
    "DE_LU_wind_generation_actual",
    "DE_LU_solar_generation_actual"
]].copy()

X.columns = ["Load", "Wind", "Solar"]

# Train/test split
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Model settings
s = 24
lags = 168
residual_lags = 336
lb_lags = [48, 168, 336]

# Standardize inputs
x_scaler = StandardScaler()

X_train_scaled = pd.DataFrame(
    x_scaler.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

X_test_scaled = pd.DataFrame(
    x_scaler.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)

# Standardize output
y_mean = y_train.mean()
y_std = y_train.std(ddof=0)

y_train_scaled = (y_train - y_mean) / y_std
y_test_scaled = (y_test - y_mean) / y_std

print("Training Inputs:", X_train_scaled.shape)
print("Testing Inputs:", X_test_scaled.shape)
print("Training Output:", y_train_scaled.shape)
print("Testing Output:", y_test_scaled.shape)

print("\nStandardized Input Statistics")
print(X_train_scaled.describe().round(4))

print("\nStandardized Output Statistics")
print(y_train_scaled.describe().round(4))

#%%
# Stationarity Test Function

def stationarity_test(series):

    series = series.dropna()

    adf_result = adfuller(series)

    kpss_result = kpss(
        series,
        regression="c",
        nlags="auto"
    )

    return {
        "ADF Statistic": adf_result[0],
        "ADF p-value": adf_result[1],
        "KPSS Statistic": kpss_result[0],
        "KPSS p-value": kpss_result[1],
        "Variance": np.var(series)
    }


# Combine training inputs and output
train_data = X_train_scaled.copy()

train_data["Price"] = y_train_scaled

stationarity_results = []

for name in train_data.columns:

    series = train_data[name]

    transformations = {
        "Original": series,
        "First Difference": series.diff(),
        "Seasonal Difference": series.diff(s),
        "Combined Difference": series.diff(s).diff()
    }

    for method, transformed in transformations.items():

        result = stationarity_test(transformed)

        result["Variable"] = name
        result["Transformation"] = method

        stationarity_results.append(result)

stationarity_table = pd.DataFrame(
    stationarity_results
)

stationarity_table = stationarity_table[[
    "Variable",
    "Transformation",
    "ADF Statistic",
    "ADF p-value",
    "KPSS Statistic",
    "KPSS p-value",
    "Variance"
]]

print("\nInput and Output Stationarity Analysis")

print(
    stationarity_table.round(6).to_string(index=False)
)

#%%
# ACF and PACF of Inputs and Output

fig, axes = plt.subplots(
    4, 2,
    figsize=(15, 14)
)

for i, name in enumerate(train_data.columns):

    series = train_data[name]

    plot_acf(
        series,
        lags=lags,
        zero=False,
        ax=axes[i, 0]
    )

    plot_pacf(
        series,
        lags=lags,
        zero=False,
        method="ywm",
        ax=axes[i, 1]
    )

    axes[i, 0].set_title(f"{name}: ACF")
    axes[i, 1].set_title(f"{name}: PACF")

    axes[i, 0].set_xlabel("Lag (Hours)")
    axes[i, 1].set_xlabel("Lag (Hours)")

    axes[i, 0].grid()
    axes[i, 1].grid()

plt.suptitle(
    "ACF and PACF of Box-Jenkins Inputs and Output"
)

plt.tight_layout()
plt.show()

#%%
# Compare Differenced Load and Price

u = X_train_scaled["Load"]
y_output = y_train_scaled

transformations = {
    "First Difference": (
        u.diff(),
        y_output.diff()
    ),
    "Seasonal Difference": (
        u.diff(s),
        y_output.diff(s)
    ),
    "Combined Difference": (
        u.diff(s).diff(),
        y_output.diff(s).diff()
    )
}

fig, axes = plt.subplots(
    3, 4,
    figsize=(20, 12)
)

for i, (name, series) in enumerate(
    transformations.items()
):

    u_diff = series[0].dropna()
    y_diff = series[1].dropna()

    plot_acf(
        u_diff,
        lags=lags,
        zero=False,
        ax=axes[i, 0]
    )

    plot_pacf(
        u_diff,
        lags=lags,
        zero=False,
        method="ywm",
        ax=axes[i, 1]
    )

    plot_acf(
        y_diff,
        lags=lags,
        zero=False,
        ax=axes[i, 2]
    )

    plot_pacf(
        y_diff,
        lags=lags,
        zero=False,
        method="ywm",
        ax=axes[i, 3]
    )

    titles = [
        "Load ACF",
        "Load PACF",
        "Price ACF",
        "Price PACF"
    ]

    for j in range(4):

        axes[i, j].set_title(
            f"{name}\n{titles[j]}"
        )

        axes[i, j].set_xlabel("Lag (Hours)")
        axes[i, j].grid()

plt.suptitle(
    "Comparison of Differencing Methods"
)

plt.tight_layout()
plt.show()

#%%
# Select Combined Differencing

u_stationary = (
    X_train_scaled["Load"]
    .diff(s)
    .diff()
    .dropna()
)

y_stationary = (
    y_train_scaled
    .diff(s)
    .diff()
    .dropna()
)

# Align input and output
bj_data = pd.concat(
    [
        u_stationary.rename("Input"),
        y_stationary.rename("Output")
    ],
    axis=1
).dropna()

u_bj = bj_data["Input"].to_numpy()
y_bj = bj_data["Output"].to_numpy()

print("\nBox-Jenkins Stationary Data")
print("Number of observations:", len(bj_data))

print("Input Mean:", round(np.mean(u_bj), 6))
print("Input Variance:", round(np.var(u_bj), 6))

print("Output Mean:", round(np.mean(y_bj), 6))
print("Output Variance:", round(np.var(y_bj), 6))

#%%
# Input Prewhitening Model Selection

ar_candidates = {
    "AR(1)": [1],
    "AR(2)": [1, 2],
    "AR(3)": [1, 2, 3],
    "AR(5)": list(range(1, 6)),
    "AR(24)": list(range(1, 25)),
    "Sparse AR Daily": [1, 2, 3, 23, 24, 25],
    "Sparse AR Weekly": [
        1, 2, 3,
        23, 24, 25,
        167, 168, 169
    ]
}

# Reusable prewhitening model comparison

def compare_prewhitening(candidates, hold_back):
    results = []
    models = {}

    for name, ar_lags in candidates.items():
        model = AutoReg(
            u_bj, lags=ar_lags, trend="n", hold_back=hold_back
        ).fit()
        residuals = model.resid
        lb = acorr_ljungbox(
            residuals, lags=lb_lags,
            model_df=len(ar_lags), return_df=True
        )
        residual_acf = acf(residuals, nlags=residual_lags, fft=True)
        models[name] = model
        results.append({
            "Model": name,
            "Parameters": len(ar_lags),
            "AIC": model.aic,
            "BIC": model.bic,
            "Residual Variance": np.var(residuals),
            "Max Absolute ACF": np.max(np.abs(residual_acf[1:])),
            **{f"LB p-value ({lag})": lb.loc[lag, "lb_pvalue"]
               for lag in lb_lags}
        })

    comparison = pd.DataFrame(results).sort_values("BIC").reset_index(drop=True)
    return comparison, models


def plot_prewhitening(models, title):
    rows = (len(models) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(15, 3 * rows), squeeze=False)
    axes = axes.flatten()

    for ax, (name, model) in zip(axes, models.items()):
        plot_acf(model.resid, lags=residual_lags, zero=False, fft=True, ax=ax)
        ax.set_title(f"{name}: Residual ACF")
        ax.set_xlabel("Lag (Hours)")
        ax.grid()

    for ax in axes[len(models):]:
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


# Use the same estimation sample within each comparison
hold_back = max(max(v) for v in ar_candidates.values())
prewhitening_comparison, prewhitening_models = compare_prewhitening(
    ar_candidates, hold_back
)
print("\nInput Prewhitening Model Comparison")
print(prewhitening_comparison.round(6).to_string(index=False))

#%%
# Compare Prewhitening Residual ACF
plot_prewhitening(prewhitening_models, "Residual ACF of Input Prewhitening Models")

#%%
# Refined Input Prewhitening Models

refined_candidates = {
    "Sparse AR Weekly": ar_candidates["Sparse AR Weekly"],

    "Extended Daily Weekly": [
        1, 2, 3,
        23, 24, 25,
        47, 48, 49,
        167, 168, 169
    ],

    "Extended Seasonal AR": [
        1, 2, 3,
        23, 24, 25,
        47, 48, 49,
        143, 144, 145,
        167, 168, 169,
        191, 192, 193
    ],

    "Extended Biweekly AR": [
        1, 2, 3,
        23, 24, 25,
        47, 48, 49,
        143, 144, 145,
        167, 168, 169,
        191, 192, 193,
        335, 336, 337
    ]
}

# Common estimation sample for refined candidates
hold_back_refined = max(max(v) for v in refined_candidates.values())
refined_comparison, refined_models = compare_prewhitening(
    refined_candidates, hold_back_refined
)
print("\nRefined Prewhitening Model Comparison")
print(refined_comparison.round(6).to_string(index=False))

#%%
# Refined Prewhitening Residual ACF
plot_prewhitening(refined_models, "Residual ACF of Refined Prewhitening Models")
#%%
# Select the Best Prewhitening Model

best_name = refined_comparison.iloc[0]["Model"]

best_model = refined_models[best_name]

best_lags = refined_candidates[best_name]

best_params = np.asarray(best_model.params)

print("\nSelected Prewhitening Model")
print("Model:", best_name)
print("AR Lags:", best_lags)
print("AR Parameters:", best_params.round(6))
print("BIC:", round(best_model.bic, 4))

# Residual whiteness test
lb = acorr_ljungbox(
    best_model.resid,
    lags=[48, 168, 336],
    model_df=len(best_lags),
    return_df=True
)

print("\nPrewhitening Residual Whiteness Test")
print(lb)

is_white = (lb["lb_pvalue"] > 0.05).all()

print("Pass Whiteness Test:", is_white)

#%%
# Apply Prewhitening Filter

from scipy.signal import lfilter

ar_filter = np.zeros(max(best_lags) + 1)
ar_filter[0] = 1

for lag, param in zip(best_lags, best_params):
    ar_filter[lag] = -param

# Apply the same filter to input and output
alpha = lfilter(ar_filter, [1], u_bj)
beta = lfilter(ar_filter, [1], y_bj)

# Remove initialization observations
alpha = alpha[hold_back_refined:]
beta = beta[hold_back_refined:]

# Verify against AutoReg residuals
filter_match = np.allclose(
    alpha,
    best_model.resid
)

print("\nPrewhitened Input and Filtered Output")
print("Input Observations:", len(alpha))
print("Output Observations:", len(beta))

print("Input Mean:", round(np.mean(alpha), 6))
print("Input Variance:", round(np.var(alpha), 6))

print("Output Mean:", round(np.mean(beta), 6))
print("Output Variance:", round(np.var(beta), 6))

print("Filter Matches AutoReg Residuals:", filter_match)

assert filter_match, "Prewhitening filter mismatch"

#%%
# Cross-Correlation Function

def cross_correlation(x, y, max_lag=168):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x - np.mean(x)
    y = y - np.mean(y)

    N = len(x)

    denominator = np.sqrt(
        np.sum(x ** 2) * np.sum(y ** 2)
    )

    lag_values = np.arange(
        -max_lag, max_lag + 1
    )

    correlations = []

    for k in lag_values:

        if k < 0:
            numerator = np.dot(
                x[-k:], y[:N + k]
            )

        elif k > 0:
            numerator = np.dot(
                x[:N - k], y[k:]
            )

        else:
            numerator = np.dot(x, y)

        correlations.append(
            numerator / denominator
        )

    return lag_values, np.array(correlations)


# Calculate CCF
ccf_lags, ccf_values = cross_correlation(
    alpha,
    beta,
    max_lag=168
)

# Approximate confidence bounds
confidence = 1.96 / np.sqrt(len(alpha))

# Plot CCF
plt.figure(figsize=(14, 5))

plt.stem(
    ccf_lags,
    ccf_values,
    label="Cross-Correlation"
)

plt.axhline(
    confidence,
    color="red",
    linestyle="--",
    label="Approximate 95% Bounds"
)

plt.axhline(
    -confidence,
    color="red",
    linestyle="--"
)

plt.axvline(
    0,
    color="black",
    linestyle=":"
)

plt.title(
    "Cross-Correlation of Prewhitened Load and Price"
)

plt.xlabel("Lag (Hours)")
plt.ylabel("Cross-Correlation")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

#%%
# Estimate Impulse Response Coefficients

positive_lags = ccf_lags >= 0

g_lags = ccf_lags[positive_lags]

g = (
    ccf_values[positive_lags]
    * np.std(beta)
    / np.std(alpha)
)

impulse_response = pd.DataFrame({
    "Lag": g_lags,
    "CCF": ccf_values[positive_lags],
    "Impulse Response": g
})

print("\nEstimated Impulse Response")

print(
    impulse_response.head(30)
    .round(6)
    .to_string(index=False)
)

# Plot impulse response
plt.figure(figsize=(12, 5))

plt.stem(
    g_lags,
    g,
    label="Impulse Response"
)

plt.axhline(
    0,
    color="black",
    linewidth=0.8
)

plt.title(
    "Estimated Impulse Response of Load on Price"
)

plt.xlabel("Lag (Hours)")
plt.ylabel("Impulse Response Coefficient")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

#%%
# G-GPAC Table

def calculate_g_gpac(g, rows=15, cols=8):

    g = np.asarray(g, dtype=float)

    table = np.full((rows, cols), np.nan)

    def get_g(lag):

        if lag < 0:
            return 0.0

        return g[lag]

    for j in range(rows):

        for k in range(1, cols + 1):

            denominator = np.zeros((k, k))

            for row in range(k):

                for col in range(k):

                    denominator[row, col] = get_g(
                        j + row - col
                    )

            numerator = denominator.copy()

            for row in range(k):

                numerator[row, -1] = get_g(
                    j + row + 1
                )

            # Check numerical stability
            if np.linalg.cond(denominator) < 1e12:

                try:

                    table[j, k - 1] = (
                        np.linalg.det(numerator)
                        / np.linalg.det(denominator)
                    )

                except (np.linalg.LinAlgError,
                        ZeroDivisionError):

                    table[j, k - 1] = np.nan

    return pd.DataFrame(
        table,
        index=range(rows),
        columns=range(1, cols + 1)
    )


g_gpac = calculate_g_gpac(
    g,
    rows=15,
    cols=8
)

print("\nG-GPAC Table")

print(g_gpac.round(3).to_string())

#%%
# Plot G-GPAC Heatmap

plt.figure(figsize=(12, 10))

sns.heatmap(
    g_gpac,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    mask=g_gpac.isna()
)

plt.title(
    "G-GPAC Table for Load-Price Transfer Function"
)

plt.xlabel("Denominator Order (k)")
plt.ylabel("Row Index (j)")

plt.tight_layout()
plt.show()

#%%
# Deterministic Transfer Function Estimation

u = np.asarray(u_bj, dtype=float)
y = np.asarray(y_bj, dtype=float)

def transfer_output(theta, u, nb, nf):

    b = theta[:nb + 1]
    f = np.r_[1.0, theta[nb + 1:]]

    return lfilter(b, f, u)


def stable_denominator(f):

    if len(f) == 1:
        return True

    poles = np.roots(f)

    return np.all(np.abs(poles) < 1)

#%%
# Transfer Function Candidates

g_candidates = [
    (0, 0),
    (1, 0),
    (3, 0),
    (12, 0),
    (0, 1),
    (1, 1),
    (0, 3),
    (1, 3),
    (3, 3)
]

# Common burn-in period
g_burn = 337

print("\nTransfer Function Candidates")

for nb, nf in g_candidates:
    print(f"G(nb={nb}, nf={nf}, delay=0)")

#%%
# Preliminary Transfer Function Estimation

def g_residuals(theta, u, y, nb, nf, burn):

    f = np.r_[1.0, theta[nb + 1:]]

    if not stable_denominator(f):
        return np.full(len(y) - burn, 1e6)

    y_hat = transfer_output(theta, u, nb, nf)

    return (y - y_hat)[burn:]


g_results = []
g_models = {}

for nb, nf in g_candidates:

    name = f"G({nb},{nf})"

    # Initialize numerator using impulse response
    theta0 = np.zeros(nb + 1 + nf)
    theta0[:nb + 1] = g[:nb + 1]

    result = least_squares(
        g_residuals,
        theta0,
        args=(u, y, nb, nf, g_burn),
        method="trf",
        max_nfev=300
    )

    theta = result.x

    b = theta[:nb + 1]
    f = np.r_[1.0, theta[nb + 1:]]

    stable = stable_denominator(f)

    if not stable:
        continue

    y_hat = transfer_output(theta, u, nb, nf)

    residual = (y - y_hat)[g_burn:]

    N = len(residual)
    p = len(theta) + 1

    sse = np.sum(residual ** 2)
    mse = sse / N
    rmse = np.sqrt(mse)

    aic = N * np.log(mse) + 2 * p
    bic = N * np.log(mse) + p * np.log(N)

    g_results.append({
        "Model": name,
        "nb": nb,
        "nf": nf,
        "Parameters": len(theta),
        "SSE": sse,
        "MSE": mse,
        "RMSE": rmse,
        "AIC": aic,
        "BIC": bic,
        "Stable": stable,
        "Converged": result.success
    })

    g_models[name] = {
        "theta": theta,
        "b": b,
        "f": f,
        "nb": nb,
        "nf": nf,
        "fitted": y_hat,
        "residual": residual
    }

    print(
        name,
        "MSE:", round(mse, 6),
        "Stable:", stable,
        "Converged:", result.success
    )


g_comparison = pd.DataFrame(g_results)

g_comparison = g_comparison.sort_values(
    "BIC"
).reset_index(drop=True)

print("\nDeterministic Transfer Function Comparison")

print(
    g_comparison.round(6).to_string(index=False)
)

#%%
# Select Preliminary G Model

valid_g = g_comparison[
    g_comparison["Stable"]
    & g_comparison["Converged"]
]

if valid_g.empty:
    raise RuntimeError("No valid G model found.")

best_g = valid_g.iloc[0]

best_g_name = best_g["Model"]

best_g_model = g_models[best_g_name]

b_est = best_g_model["b"]
f_est = best_g_model["f"]

y_g_hat = best_g_model["fitted"]

# Preliminary noise component
v = (y - y_g_hat)[g_burn:]

print("\nSelected Deterministic Transfer Function")

print("Model:", best_g_name)
print("Numerator Order:", best_g_model["nb"])
print("Denominator Order:", best_g_model["nf"])
print("Input Delay:", 0)

print("B Polynomial:", b_est.round(6))
print("F Polynomial:", f_est.round(6))

print("Noise Mean:", round(np.mean(v), 6))
print("Noise Variance:", round(np.var(v), 6))

original_variance = np.var(y[g_burn:])

variance_reduction = (
    1 - np.var(v) / original_variance
) * 100

print(
    "Variance Reduction (%):",
    round(variance_reduction, 4)
)

#%%
# ACF and PACF of Preliminary Noise Component

lags = 168

fig, axes = plt.subplots(
    2, 1,
    figsize=(14, 8)
)

plot_acf(
    v,
    lags=lags,
    ax=axes[0],
    zero=False
)

axes[0].set_title(
    "ACF of Preliminary Noise Component"
)

plot_pacf(
    v,
    lags=lags,
    ax=axes[1],
    method="ywm",
    zero=False
)

axes[1].set_title(
    "PACF of Preliminary Noise Component"
)

for ax in axes:
    ax.set_xlabel("Lag (Hours)")
    ax.grid(True)

plt.tight_layout()
plt.show()

#%%
# H-GPAC Identification

def calculate_h_gpac(r, j_max=10, k_max=8):

    table = np.full((j_max, k_max), np.nan)

    for j in range(j_max):
        for k in range(1, k_max + 1):

            denominator = np.zeros((k, k))

            for row in range(k):
                for col in range(k):

                    lag = abs(j + row - col)
                    denominator[row, col] = r[lag]

            numerator = denominator.copy()

            for row in range(k):
                numerator[row, -1] = r[j + row + 1]

            det_den = np.linalg.det(denominator)
            det_num = np.linalg.det(numerator)

            if abs(det_den) > 1e-12:
                table[j, k - 1] = det_num / det_den

    return pd.DataFrame(
        table,
        index=range(j_max),
        columns=range(1, k_max + 1)
    )


# Non-seasonal H-GPAC
j_max = 10
k_max = 8

r_v = acf(
    v,
    nlags=j_max + k_max,
    fft=True
)

h_gpac = calculate_h_gpac(
    r_v,
    j_max=j_max,
    k_max=k_max
)

print("\nH-GPAC Table")

print(h_gpac.round(3))

#%%
# Seasonal H-GPAC

s = 24

seasonal_j = 8
seasonal_k = 7

r_v_full = acf(
    v,
    nlags=s * (seasonal_j + seasonal_k),
    fft=True
)

r_v_seasonal = r_v_full[::s]

h_seasonal_gpac = calculate_h_gpac(
    r_v_seasonal,
    j_max=seasonal_j,
    k_max=seasonal_k
)

print("\nSeasonal H-GPAC Table")

print(h_seasonal_gpac.round(3))

print("\nSeasonal Autocorrelation")

for i in range(8):

    print(
        f"Lag {i * s}:",
        round(r_v_seasonal[i], 6)
    )

#%%
# H-GPAC Heatmaps

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 7)
)

sns.heatmap(
    h_gpac,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    ax=axes[0]
)

axes[0].set_title(
    "Non-seasonal H-GPAC Table"
)

axes[0].set_xlabel("Denominator Order (k)")
axes[0].set_ylabel("Row Index (j)")

sns.heatmap(
    h_seasonal_gpac,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    ax=axes[1]
)

axes[1].set_title(
    "Seasonal H-GPAC Table (s=24)"
)

axes[1].set_xlabel("Denominator Order (k)")
axes[1].set_ylabel("Row Index (j)")

plt.tight_layout()
plt.show()

#%%
# Joint Box-Jenkins Residual Function

from scipy.signal import lfilter
from scipy.optimize import least_squares

def bj_polynomials(params, p, q, s=24):

    # Deterministic component
    B = np.array([params[0]])
    F = np.r_[1.0, params[1:4]]

    # Non-seasonal AR polynomial
    D = np.r_[1.0, params[4:4+p]]

    # Non-seasonal MA polynomial
    C_ns = np.r_[1.0, params[4+p:4+p+q]]

    # Seasonal MA polynomial
    C_s = np.zeros(s + 1)
    C_s[0] = 1.0
    C_s[s] = params[-1]

    # Multiplicative MA polynomial
    C = np.convolve(C_ns, C_s)

    return B, F, C, D


def is_stable(poly):

    if len(poly) <= 1:
        return True

    return np.all(np.abs(np.roots(poly)) < 1)


def bj_residuals(params, u, y, p, q,
                 s=24, burn_in=336):

    B, F, C, D = bj_polynomials(
        params, p, q, s
    )

    # Stability and invertibility
    if not (
        is_stable(F)
        and is_stable(D)
        and is_stable(C)
    ):
        return np.full(
            len(y) - burn_in,
            1e6
        )

    # Deterministic component
    y_g = lfilter(B, F, u)

    # Noise component
    v = y - y_g

    # Estimated innovations
    e = lfilter(D, C, v)

    return e[burn_in:]

#%%
# Joint LM Estimation Function

def estimate_bj(u, y, p, q,
                s=24, burn_in=336):

    # Initial G parameters
    g_initial = np.array([
        0.518584,
        -0.176117,
        0.031491,
        0.226075
    ])

    # Initial H parameters
    ar_initial = np.zeros(p)
    ma_initial = np.zeros(q)

    # Initial seasonal MA parameter
    seasonal_initial = np.array([-0.8])

    theta_initial = np.r_[
        g_initial,
        ar_initial,
        ma_initial,
        seasonal_initial
    ]

    result = least_squares(
        bj_residuals,
        theta_initial,
        args=(u, y, p, q, s, burn_in),
        method="lm",
        max_nfev=500,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8
    )

    theta = result.x

    B, F, C, D = bj_polynomials(
        theta, p, q, s
    )

    e = bj_residuals(
        theta, u, y, p, q, s, burn_in
    )

    N = len(e)
    k = len(theta) + 1

    SSE = np.sum(e ** 2)
    MSE = SSE / N
    RMSE = np.sqrt(MSE)

    AIC = N * np.log(MSE) + 2 * k
    BIC = N * np.log(MSE) + k * np.log(N)

    stable = (
        is_stable(F)
        and is_stable(D)
        and is_stable(C)
    )

    return {
        "p": p,
        "q": q,
        "Parameters": len(theta),
        "SSE": SSE,
        "MSE": MSE,
        "RMSE": RMSE,
        "AIC": AIC,
        "BIC": BIC,
        "Stable": stable,
        "Converged": result.success,
        "Theta": theta,
        "B": B,
        "F": F,
        "C": C,
        "D": D,
        "Residuals": e,
        "LM Result": result
    }

#%%
# Joint BJ Model Comparison

u_bj = np.asarray(u).ravel()
y_bj = np.asarray(y).ravel()

assert len(u_bj) == len(y_bj)
assert np.isfinite(u_bj).all()
assert np.isfinite(y_bj).all()

bj_candidates = {
    "BJ-1": (0, 0),
    "BJ-2": (1, 0),
    "BJ-3": (0, 1),
    "BJ-4": (1, 1),
    "BJ-5": (3, 0)
}

bj_results = {}
bj_rows = []

for name, (p, q) in bj_candidates.items():

    result = estimate_bj(
        u_bj,
        y_bj,
        p=p,
        q=q,
        s=24,
        burn_in=336
    )

    bj_results[name] = result

    bj_rows.append({
        "Model": name,
        "p": p,
        "q": q,
        "Parameters": result["Parameters"],
        "SSE": result["SSE"],
        "MSE": result["MSE"],
        "RMSE": result["RMSE"],
        "AIC": result["AIC"],
        "BIC": result["BIC"],
        "Stable": result["Stable"],
        "Converged": result["Converged"]
    })

    print(
        name,
        "MSE:", round(result["MSE"], 6),
        "Stable:", result["Stable"],
        "Converged:", result["Converged"]
    )

bj_comparison = pd.DataFrame(bj_rows)

bj_comparison = bj_comparison.sort_values(
    "BIC"
).reset_index(drop=True)

print("\nJoint Box-Jenkins Model Comparison")
print(bj_comparison.to_string(index=False))

#%%
# Select Best Box-Jenkins Model

valid_bj = bj_comparison[
    bj_comparison["Stable"]
    & bj_comparison["Converged"]
    & np.isfinite(bj_comparison["BIC"])
]

if valid_bj.empty:
    raise RuntimeError(
        "No stable and converged BJ model."
    )

best_bj_name = valid_bj.iloc[0]["Model"]
best_bj = bj_results[best_bj_name]

print("\nSelected Box-Jenkins Model")
print("Model:", best_bj_name)
print("Non-seasonal AR Order:", best_bj["p"])
print("Non-seasonal MA Order:", best_bj["q"])
print("Seasonal MA Order: 1")
print("Seasonal Period: 24")

print("\nEstimated Parameters")
print("B Polynomial:", best_bj["B"])
print("F Polynomial:", best_bj["F"])
print("C Polynomial:", best_bj["C"])
print("D Polynomial:", best_bj["D"])

print("\nModel Performance")
print("SSE:", round(best_bj["SSE"], 6))
print("MSE:", round(best_bj["MSE"], 6))
print("RMSE:", round(best_bj["RMSE"], 6))
print("AIC:", round(best_bj["AIC"], 4))
print("BIC:", round(best_bj["BIC"], 4))

print(
    "Seasonal MA Parameter:",
    round(best_bj["Theta"][-1], 6)
)

#%%
# Parameter Covariance and Confidence Intervals

from scipy.stats import norm

theta = best_bj["Theta"]
e_bj = best_bj["Residuals"]
J = best_bj["LM Result"].jac

N = len(e_bj)
k = len(theta)

sigma2_bj = np.sum(e_bj ** 2) / (N - k)

Hessian = J.T @ J

cov_bj = sigma2_bj * np.linalg.pinv(Hessian)

standard_errors = np.sqrt(np.diag(cov_bj))

lower_ci = theta - 1.96 * standard_errors
upper_ci = theta + 1.96 * standard_errors

z_statistics = theta / standard_errors
p_values = 2 * norm.sf(np.abs(z_statistics))

parameter_names = (
    ["b0", "f1", "f2", "f3"]
    + [f"d{i+1}" for i in range(best_bj["p"])]
    + [f"c{i+1}" for i in range(best_bj["q"])]
    + ["Seasonal MA(24)"]
)

parameter_table = pd.DataFrame({
    "Parameter": parameter_names,
    "Estimate": theta,
    "Standard Error": standard_errors,
    "Lower 95% CI": lower_ci,
    "Upper 95% CI": upper_ci,
    "p-value": p_values
})

parameter_table["Significant"] = (
    (lower_ci > 0) | (upper_ci < 0)
)

print("\nEstimated Innovation Variance:")
print(round(sigma2_bj, 6))

print("\nParameter Covariance Matrix")
print(np.round(cov_bj, 6))

print("\nJacobian Rank:", np.linalg.matrix_rank(J))
print("Number of Parameters:", k)
print("Hessian Condition Number:", np.linalg.cond(Hessian))

print("\nParameter Confidence Intervals")
print(parameter_table.round(6).to_string(index=False))

#%%
# Box-Jenkins Residual Analysis

from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.tsaplots import plot_pacf

lags = 168

print("\nBox-Jenkins Residual Statistics")
print("Mean:", round(np.mean(e_bj), 6))
print("Variance:", round(np.var(e_bj), 6))
print("Standard Deviation:", round(np.std(e_bj), 6))

fig, axes = plt.subplots(3, 1, figsize=(14, 10))

axes[0].plot(e_bj, linewidth=0.7)
axes[0].axhline(0, color="red", linestyle="--")
axes[0].set_title("Box-Jenkins Model Residuals")
axes[0].set_xlabel("Observation")
axes[0].set_ylabel("Residual")
axes[0].grid(True)

plot_acf(
    e_bj,
    lags=lags,
    zero=False,
    ax=axes[1]
)

axes[1].set_title("ACF of Box-Jenkins Residuals")
axes[1].set_xlabel("Lag (Hours)")
axes[1].set_ylabel("ACF")
axes[1].grid(True)

plot_pacf(
    e_bj,
    lags=lags,
    zero=False,
    method="ywm",
    ax=axes[2]
)

axes[2].set_title("PACF of Box-Jenkins Residuals")
axes[2].set_xlabel("Lag (Hours)")
axes[2].set_ylabel("PACF")
axes[2].grid(True)

plt.tight_layout()
plt.show()

#%%
# Residual Whiteness Tests

from scipy.stats import chi2
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox

test_lags = [24, 48, 168, 336]
alpha = 0.05

N = len(e_bj)
k = len(best_bj["Theta"])

residual_acf = acf(
    e_bj,
    nlags=max(test_lags),
    fft=True
)

whiteness_results = []

for h in test_lags:

    Q = N * np.sum(residual_acf[1:h+1] ** 2)

    df_q = h - k

    critical_value = chi2.ppf(
        1 - alpha,
        df=df_q
    )

    p_value = chi2.sf(Q, df=df_q)

    lb = acorr_ljungbox(
        e_bj,
        lags=[h],
        model_df=k,
        return_df=True
    )

    lb_stat = lb["lb_stat"].iloc[0]
    lb_pvalue = lb["lb_pvalue"].iloc[0]

    whiteness_results.append({
        "Lag": h,
        "Degrees of Freedom": df_q,
        "Q Statistic": Q,
        "Critical Value": critical_value,
        "Q p-value": p_value,
        "Ljung-Box Statistic": lb_stat,
        "LB p-value": lb_pvalue,
        "Pass Q Test": Q < critical_value,
        "Pass LB Test": lb_pvalue > alpha
    })

whiteness_table = pd.DataFrame(whiteness_results)

print("\nBox-Jenkins Residual Whiteness Tests")
print(whiteness_table.to_string(index=False))

print(
    "\nPass All Whiteness Tests:",
    whiteness_table["Pass LB Test"].all()
    and whiteness_table["Pass Q Test"].all()
)

#%%
# Restricted Box-Jenkins Model Refinement

def estimate_restricted_bj(fixed_indices):

    p, q = 3, 0
    burn_in = 336

    # Initialize using BJ-5 estimates
    theta_full = bj_results["BJ-5"]["Theta"].copy()

    parameter_names = [
        "b0", "f1", "f2", "f3",
        "d1", "d2", "d3", "Seasonal MA(24)"
    ]

    # Identify free parameters
    free_mask = np.ones(len(theta_full), dtype=bool)
    free_mask[fixed_indices] = False

    theta_full[fixed_indices] = 0.0

    # Reconstruct the complete parameter vector
    def expand_theta(theta_free):

        theta = np.zeros(len(theta_full))
        theta[free_mask] = theta_free

        return theta

    # Reuse the existing BJ residual function
    def restricted_residuals(theta_free):

        theta = expand_theta(theta_free)

        return bj_residuals(
            theta,
            u_bj,
            y_bj,
            p, q, s,
            burn_in
        )

    # LM estimation
    result = least_squares(
        restricted_residuals,
        theta_full[free_mask],
        method="lm",
        max_nfev=1000,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8
    )

    theta = expand_theta(result.x)

    B, F, C, D = bj_polynomials(
        theta, p, q, s
    )

    e = restricted_residuals(result.x)

    N = len(e)
    k = len(result.x)

    SSE = np.sum(e ** 2)
    MSE = SSE / N
    RMSE = np.sqrt(MSE)

    # Include innovation variance in AIC and BIC
    AIC = N * np.log(MSE) + 2 * (k + 1)
    BIC = N * np.log(MSE) + (k + 1) * np.log(N)

    stable = is_stable(F) and is_stable(D)
    invertible = is_stable(C)

    # Parameter confidence intervals
    J = result.jac

    sigma2 = SSE / (N - k)

    cov = sigma2 * np.linalg.pinv(J.T @ J)

    se = np.sqrt(np.diag(cov))

    lower = result.x - 1.96 * se
    upper = result.x + 1.96 * se

    parameter_table = pd.DataFrame({
        "Parameter": np.array(parameter_names)[free_mask],
        "Estimate": result.x,
        "Standard Error": se,
        "Lower 95% CI": lower,
        "Upper 95% CI": upper
    })

    parameter_table["Significant"] = (
        (lower > 0) | (upper < 0)
    )

    return {
        "p": p,
        "q": q,
        "Parameters": k,
        "Theta": theta,
        "Free Theta": result.x,
        "Free Mask": free_mask,
        "B": B,
        "F": F,
        "C": C,
        "D": D,
        "SSE": SSE,
        "MSE": MSE,
        "RMSE": RMSE,
        "AIC": AIC,
        "BIC": BIC,
        "Stable": stable,
        "Invertible": invertible,
        "Converged": result.success,
        "Residuals": e,
        "LM Result": result,
        "Covariance": cov,
        "Parameter Table": parameter_table,
        "Jacobian Rank": np.linalg.matrix_rank(J),
        "Hessian Condition Number": np.linalg.cond(J.T @ J)
    }


# Define parameter restrictions
restricted_candidates = {
    "BJ-5": [],
    "BJ-6": [2],
    "BJ-7": [5],
    "BJ-8": [2, 5]
}

restricted_models = {}
restricted_rows = []

for name, fixed_indices in restricted_candidates.items():

    model = estimate_restricted_bj(fixed_indices)

    restricted_models[name] = model

    restricted_rows.append({
        "Model": name,
        "Parameters": model["Parameters"],
        "SSE": model["SSE"],
        "MSE": model["MSE"],
        "RMSE": model["RMSE"],
        "AIC": model["AIC"],
        "BIC": model["BIC"],
        "Stable": model["Stable"],
        "Invertible": model["Invertible"],
        "Converged": model["Converged"]
    })

    print("\n", name)
    print("MSE:", round(model["MSE"], 6))
    print("BIC:", round(model["BIC"], 4))
    print("Stable:", model["Stable"])
    print("Invertible:", model["Invertible"])
    print("Converged:", model["Converged"])

    print(
        model["Parameter Table"]
        .round(6).to_string(index=False)
    )

restricted_comparison = pd.DataFrame(
    restricted_rows
).sort_values("BIC").reset_index(drop=True)

print("\nRestricted BJ Model Comparison")

print(
    restricted_comparison
    .round(6).to_string(index=False)
)

#%%
# Restricted Model Residual Whiteness Tests

test_lags = [24, 48, 168, 336]
significance_level = 0.05

restricted_whiteness_rows = []

for name, model in restricted_models.items():

    if not (
        model["Stable"]
        and model["Invertible"]
        and model["Converged"]
    ):
        continue

    e = model["Residuals"]

    N = len(e)
    k = model["Parameters"]

    r = acf(
        e,
        nlags=max(test_lags),
        fft=True
    )

    lb = acorr_ljungbox(
        e,
        lags=test_lags,
        model_df=k,
        return_df=True
    )

    for h in test_lags:

        Q = N * np.sum(r[1:h+1] ** 2)

        df_q = h - k

        critical_value = chi2.ppf(
            1 - significance_level,
            df=df_q
        )

        q_pvalue = chi2.sf(Q, df=df_q)

        restricted_whiteness_rows.append({
            "Model": name,
            "Lag": h,
            "Q Statistic": Q,
            "Critical Value": critical_value,
            "Q p-value": q_pvalue,
            "LB Statistic": lb.loc[h, "lb_stat"],
            "LB p-value": lb.loc[h, "lb_pvalue"],
            "Pass Q Test": q_pvalue > significance_level,
            "Pass LB Test": (
                lb.loc[h, "lb_pvalue"] > significance_level
            )
        })

restricted_whiteness = pd.DataFrame(
    restricted_whiteness_rows
)

print("\nRestricted Model Whiteness Tests")

print(
    restricted_whiteness.to_string(index=False)
)

#%%
# Compare Restricted BJ Residual ACF

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 8)
)

for ax, (name, model) in zip(
    axes.flatten(),
    restricted_models.items()
):

    if not (
        model["Stable"]
        and model["Invertible"]
        and model["Converged"]
    ):
        ax.set_title(f"{name}: Invalid Model")
        ax.axis("off")
        continue

    plot_acf(
        model["Residuals"],
        lags=168,
        zero=False,
        fft=True,
        ax=ax
    )

    ax.set_title(f"{name}: Residual ACF")
    ax.set_xlabel("Lag (Hours)")
    ax.set_ylabel("ACF")

    ax.set_ylim(-0.15, 0.15)
    ax.grid(True)

plt.suptitle(
    "Residual ACF Comparison of Restricted BJ Models"
)

plt.tight_layout()
plt.show()

#%%
# Final Box-Jenkins Model Selection

valid_restricted = restricted_comparison[
    restricted_comparison["Stable"]
    & restricted_comparison["Invertible"]
    & restricted_comparison["Converged"]
    & np.isfinite(restricted_comparison["BIC"])
]

if valid_restricted.empty:
    raise RuntimeError("No valid restricted BJ model.")

final_bj_name = valid_restricted.iloc[0]["Model"]
final_bj = restricted_models[final_bj_name]

B_final = final_bj["B"]
F_final = final_bj["F"]
C_final = final_bj["C"]
D_final = final_bj["D"]

e_final = final_bj["Residuals"]

print("\nFinal Box-Jenkins Model")
print("Model:", final_bj_name)
print("Number of Parameters:", final_bj["Parameters"])

print("\nFinal Polynomials")
print("B:", B_final.round(6))
print("F:", F_final.round(6))
print("C:", C_final.round(6))
print("D:", D_final.round(6))

print("\nFinal Model Performance")
print("SSE:", round(final_bj["SSE"], 6))
print("MSE:", round(final_bj["MSE"], 6))
print("RMSE:", round(final_bj["RMSE"], 6))
print("AIC:", round(final_bj["AIC"], 6))
print("BIC:", round(final_bj["BIC"], 6))

print("\nParameter Confidence Intervals")
print(
    final_bj["Parameter Table"]
    .round(6).to_string(index=False)
)

print("\nJacobian Rank:",
      final_bj["Jacobian Rank"])

print("Hessian Condition Number:",
      final_bj["Hessian Condition Number"])

print("\nFinal Residual Whiteness Tests")
print(
    restricted_whiteness[
        restricted_whiteness["Model"] == final_bj_name
    ].to_string(index=False)
)

#%%
# Additional BJ-8 Diagnostics: S-test

e = np.asarray(e_final, dtype=float).ravel()

# Reconstruct prewhitened input
prewhitened_load = lfilter(
    ar_filter, [1], u_bj
)

prewhitened_load = prewhitened_load[
    hold_back_refined:
]

# Check original lengths
print("Residual length:", len(e))
print("Prewhitened input length:", len(prewhitened_load))

# Align the common ending interval
N = min(len(e), len(prewhitened_load))

e_aligned = e[-N:]
input_aligned = prewhitened_load[-N:]

# Cross-correlation
h = 24

lags, correlations = cross_correlation(
    input_aligned, e_aligned, max_lag=h
)

lags = np.asarray(lags)
correlations = np.asarray(correlations)

r = correlations[lags >= 0]

# S-test
S = N * np.sum(r ** 2)

df_s = len(r)
critical_s = chi2.ppf(0.95, df=df_s)
p_s = chi2.sf(S, df=df_s)

print("\nBJ-8 S-test")
print("Aligned observations:", N)
print("Degrees of freedom:", df_s)
print("S statistic:", round(S, 4))
print("S critical value:", round(critical_s, 4))
print("S p-value:", p_s)
print("Maximum absolute CCF:",
      round(np.max(np.abs(r)), 4))
print("Pass S-test:", S < critical_s)
#%%
# Zero-pole cancellation analysis
# z-plane convention

G_zeros = np.roots(B_final)
G_poles = np.roots(F_final)

H_zeros = np.roots(C_final)
H_poles = np.roots(D_final)

def min_root_distance(zeros, poles):
    if len(zeros) == 0 or len(poles) == 0:
        return np.nan

    distances = np.abs(
        zeros[:, None] - poles[None, :]
    )

    return np.min(distances)

print("\nZero-Pole Cancellation Analysis")

print("G poles:", G_poles)
print("H poles:", H_poles)

print("Maximum G pole magnitude:",
      round(np.max(np.abs(G_poles)), 4))

print("Maximum H pole magnitude:",
      round(np.max(np.abs(H_poles)), 4))

print("Minimum H zero magnitude:",
      round(np.min(np.abs(H_zeros)), 4))

print("Maximum H zero magnitude:",
      round(np.max(np.abs(H_zeros)), 4))

print("G minimum zero-pole distance:",
      min_root_distance(G_zeros, G_poles))

print("H minimum zero-pole distance:",
      round(min_root_distance(H_zeros, H_poles), 4))

#%%
# Innovation variance conversion

innovation_var = np.var(e_final, ddof=0)

innovation_var_rescaled = (
    innovation_var * y_std ** 2
)

print("\nInnovation Variance")
print("Standardized innovation variance:",
      round(innovation_var, 6))

print("Training price standard deviation:",
      round(y_std, 6))

print("Rescaled innovation variance:",
      round(innovation_var_rescaled, 4))
print("\nBJ-8 Parameter Covariance Matrix")
print(final_bj["Covariance"])