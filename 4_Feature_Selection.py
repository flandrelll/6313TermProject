#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

# Load cleaned dataset
df = pd.read_csv(
    "DE_LU_electricity_weather_cleaned.csv",
    index_col="utc_timestamp",
    parse_dates=True
)

df = df.asfreq("h")

assert df.notna().all().all(), "Missing values detected"

# Define dependent and independent variables
y = df["DE_LU_price_day_ahead"]

X = df[[
    "DE_LU_load_actual_entsoe_transparency",
    "DE_LU_wind_generation_actual",
    "DE_LU_solar_generation_actual",
    "temperature"
]].copy()

# Rename features for readability
X.columns = ["Load", "Wind", "Solar", "Temperature"]

# Train/test split (80/20)
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Model settings
significance_level = 0.05
hac_lags = 168
lags = 168
test_lags = [24, 48, 168]
pca_threshold = 0.95

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

#%%
# Standardization

scaler = StandardScaler()

X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)

print("\nStandardized Training Data")
print(X_train_scaled.head().round(4))

print("\nMean:")
print(X_train_scaled.mean().round(4))

print("\nVariance:")
print(X_train_scaled.var(ddof=0).round(4))

#%%
# Singular Value Decomposition

U, singular_values, Vt = np.linalg.svd(
    X_train_scaled,
    full_matrices=False
)

print("\nSingular Values:")
print(singular_values.round(4))

#%%
# Condition Number

condition_number = (
    singular_values[0] / singular_values[-1]
)

print("\nCondition Number:")
print(round(condition_number, 4))
#%%
# Variance Inflation Factor (VIF)

X_vif = sm.add_constant(X_train_scaled)

vif_table = pd.DataFrame({
    "Feature": X_vif.columns,
    "VIF": [
        variance_inflation_factor(X_vif.values, i)
        for i in range(X_vif.shape[1])
    ]
})

# Remove intercept from the table
vif_table = vif_table[vif_table["Feature"] != "const"]

print("\nVariance Inflation Factor:")
print(vif_table.round(4).to_string(index=False))
#%%
# Principal Component Analysis (PCA)

pca = PCA()
pca.fit(X_train_scaled)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

pca_table = pd.DataFrame({
    "Component": [
        f"PC{i+1}" for i in range(len(explained_variance))
    ],
    "Explained Variance": explained_variance,
    "Cumulative Variance": cumulative_variance
})

print("\nPCA Results:")
print(pca_table.round(4).to_string(index=False))

n_components = np.searchsorted(cumulative_variance, pca_threshold) + 1
print("Required Principal Components:", n_components)
print("Original Number of Features:", X_train.shape[1])

#%%
# Plot PCA Explained Variance

components = np.arange(1, len(explained_variance) + 1)

plt.figure(figsize=(10, 5))

plt.bar(
    components,
    explained_variance,
    alpha=0.6,
    label="Individual Explained Variance"
)

plt.plot(
    components,
    cumulative_variance,
    marker="o",
    label="Cumulative Explained Variance"
)

plt.axhline(
    y=pca_threshold,
    color="red",
    linestyle="--",
    label=f"{pca_threshold:.0%} Threshold"
)

plt.title("PCA Explained Variance")
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.xticks(components)
plt.ylim(0, 1.05)
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
#%%
# Backward Stepwise Regression

selected_features = X_train.columns.tolist()

while selected_features:

    X_selected = sm.add_constant(
        X_train[selected_features]
    )

    model = sm.OLS(y_train, X_selected).fit()

    # Exclude intercept
    p_values = model.pvalues.drop("const")

    max_p_value = p_values.max()
    worst_feature = p_values.idxmax()

    print("\nCurrent Features:", selected_features)
    print(p_values.round(6))

    if max_p_value > significance_level:

        print("Removing:", worst_feature)
        selected_features.remove(worst_feature)

    else:
        print("All remaining features are significant.")
        break

print("\nFinal Selected Features:")
print(selected_features)
#%%
# Section 12: Full Multiple Linear Regression

full_features = X_train.columns.tolist()

X_train_final = sm.add_constant(
    X_train[full_features],
    has_constant="add"
)

X_test_final = sm.add_constant(
    X_test[full_features],
    has_constant="add"
)

mlr_model = sm.OLS(
    y_train,
    X_train_final
).fit()

print("\nMultiple Linear Regression Results")
print(mlr_model.summary())
#%%
# Training fitted values and residuals

mlr_fitted = mlr_model.fittedvalues
mlr_residuals = mlr_model.resid

mlr_train_mse = mean_squared_error(
    y_train, mlr_fitted
)

mlr_train_rmse = np.sqrt(mlr_train_mse)

print("\nMultiple Linear Regression")
print("Training MSE:", round(mlr_train_mse, 4))
print("Training RMSE:", round(mlr_train_rmse, 4))
print("R-squared:", round(mlr_model.rsquared, 4))
print("Adjusted R-squared:",
      round(mlr_model.rsquared_adj, 4))

#%%
# Residual Statistics

residual_mean = np.mean(mlr_residuals)
residual_variance = np.var(mlr_residuals)

print("\nMLR Residual Statistics")
print("Mean:", round(residual_mean, 6))
print("Variance:", round(residual_variance, 4))

#%%
# Plot MLR Residuals

plt.figure(figsize=(12, 5))

plt.plot(
    mlr_residuals.index,
    mlr_residuals,
    label="Residuals",
    alpha=0.7
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.title("Multiple Linear Regression Residuals")
plt.xlabel("Time")
plt.ylabel("Residual (EUR/MWh)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()


#%%
# Residual ACF


fig, ax = plt.subplots(figsize=(12, 5))

plot_acf(
    mlr_residuals,
    lags=lags,
    zero=False,
    ax=ax,
    bartlett_confint=False
)

ax.set_title("ACF of MLR Residuals")
ax.set_xlabel("Lag (Hours)")
ax.set_ylabel("Autocorrelation")

plt.grid()
plt.tight_layout()
plt.show()

#%%
# Residual Whiteness Test

q_test = acorr_ljungbox(
    mlr_residuals,
    lags=test_lags,
    boxpierce=True,
    return_df=True
)

print("\nResidual Whiteness Test")
print(q_test)

#%%
# HAC Robust Standard Errors

mlr_hac = mlr_model.get_robustcov_results(
    cov_type="HAC",
    maxlags=hac_lags
)

print("\nMLR with HAC Robust Standard Errors")
print(mlr_hac.summary())

#%%
# Backward Stepwise Regression with HAC

selected_features_hac = X_train.columns.tolist()


while selected_features_hac:

    X_selected = sm.add_constant(
        X_train[selected_features_hac]
    )

    model_hac = sm.OLS(
        y_train,
        X_selected
    ).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": hac_lags},
        use_t=True
    )

    p_values = model_hac.pvalues.drop("const")

    max_p_value = p_values.max()
    worst_feature = p_values.idxmax()

    print("\nCurrent Features:", selected_features_hac)
    print(p_values.to_string())

    if max_p_value > significance_level:

        print("Removing:", worst_feature)
        selected_features_hac.remove(worst_feature)

    else:
        print("All remaining features are significant.")
        break

print("\nHAC Selected Features:")
print(selected_features_hac)
#%%
# Final Feature Selection Summary
feature_summary = vif_table.copy()
feature_summary["OLS Selected"] = feature_summary["Feature"].isin(selected_features)
feature_summary["HAC Selected"] = feature_summary["Feature"].isin(selected_features_hac)
print("\nFinal Feature Selection Summary")
print(feature_summary.round(4).to_string(index=False))

#%%
# Reduced Multiple Linear Regression

X_train_reduced = sm.add_constant(
    X_train[selected_features_hac],
    has_constant="add"
)

X_test_reduced = sm.add_constant(
    X_test[selected_features_hac],
    has_constant="add"
)

mlr_reduced = sm.OLS(
    y_train,
    X_train_reduced
).fit()

print("\nReduced MLR Model")
print(mlr_reduced.summary())

mlr_reduced_hac = mlr_reduced.get_robustcov_results(
    cov_type="HAC",
    maxlags=hac_lags
)

print("\nReduced MLR with HAC")
print(mlr_reduced_hac.summary())

#%%
# Full vs Reduced MLR

regression_comparison = pd.DataFrame({
    "Model": ["Full MLR", "Reduced MLR"],
    "Number of Features": [
        len(full_features),
        len(selected_features_hac)
    ],
    "R-squared": [
        mlr_model.rsquared,
        mlr_reduced.rsquared
    ],
    "Adjusted R-squared": [
        mlr_model.rsquared_adj,
        mlr_reduced.rsquared_adj
    ],
    "AIC": [
        mlr_model.aic,
        mlr_reduced.aic
    ],
    "BIC": [
        mlr_model.bic,
        mlr_reduced.bic
    ],
    "Training MSE": [
        mlr_train_mse,
        mean_squared_error(
            y_train,
            mlr_reduced.fittedvalues
        )
    ]
})

print("\nRegression Model Comparison")
print(regression_comparison.round(4).to_string(index=False))

#%%
# MLR Test Prediction

mlr_full_pred = mlr_model.predict(X_test_final)

mlr_reduced_pred = mlr_reduced.predict(X_test_reduced)

mlr_full_test_mse = mean_squared_error(
    y_test, mlr_full_pred
)

mlr_reduced_test_mse = mean_squared_error(
    y_test, mlr_reduced_pred
)

mlr_test_comparison = pd.DataFrame({
    "Model": ["Full MLR", "Reduced MLR"],
    "Test MSE": [
        mlr_full_test_mse,
        mlr_reduced_test_mse
    ],
    "Test RMSE": [
        np.sqrt(mlr_full_test_mse),
        np.sqrt(mlr_reduced_test_mse)
    ]
})

print("\nMLR Test Performance")
print(mlr_test_comparison.round(4).to_string(index=False))

# Combined regression comparison
regression_comparison["Training RMSE"] = np.sqrt(regression_comparison["Training MSE"])
regression_comparison = regression_comparison.merge(mlr_test_comparison, on="Model", validate="one_to_one")
print("\nFinal Regression Model Comparison")
print(regression_comparison.round(4).to_string(index=False))
print("Note: Test predictions are conditional on observed test-period inputs.")
#%%
# Plot Training, Testing and Reduced MLR Prediction

plt.figure(figsize=(14, 6))

plt.plot(
    y_train.index,
    y_train,
    label="Training Actual",
    color="steelblue",
    alpha=0.7
)

plt.plot(
    y_test.index,
    y_test,
    label="Testing Actual",
    color="green",
    alpha=0.7
)

plt.plot(
    y_test.index,
    mlr_reduced_pred,
    label="Reduced MLR Prediction",
    color="darkorange",
    alpha=0.8
)

plt.axvline(
    x=y_test.index[0],
    color="black",
    linestyle="--",
    label="Train/Test Split"
)

plt.title("Reduced MLR: Training, Testing and Prediction")
plt.xlabel("Time")
plt.ylabel("Electricity Price (EUR/MWh)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

#%%
# Reduced MLR Residual Diagnostics

reduced_residuals = mlr_reduced.resid

print("\nReduced MLR Residual Statistics")
print("Mean:", round(np.mean(reduced_residuals), 6))
print("Variance:", round(np.var(reduced_residuals), 4))

reduced_q_test = acorr_ljungbox(
    reduced_residuals,
    lags=test_lags,
    boxpierce=True,
    return_df=True
)

print("\nReduced MLR Residual Whiteness Test")
print(reduced_q_test)

#%%
# ACF of Reduced MLR Residuals


fig, ax = plt.subplots(figsize=(12, 5))

plot_acf(
    reduced_residuals,
    lags=lags,
    zero=False,
    ax=ax,
    bartlett_confint=False
)

ax.set_title("ACF of Reduced MLR Residuals")
ax.set_xlabel("Lag (Hours)")
ax.set_ylabel("Autocorrelation")

plt.grid()
plt.tight_layout()
plt.show()

#%%
# Time Series Cross-Validation for Reduced MLR
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm

n_splits = 5
features = ['Load', 'Wind', 'Solar']

X_cv = X_train[features]
y_cv = y_train

tscv = TimeSeriesSplit(n_splits=n_splits)

cv_results = []

for fold, (train_idx, val_idx) in enumerate(tscv.split(X_cv), 1):

    X_fit = X_cv.iloc[train_idx]
    y_fit = y_cv.iloc[train_idx]

    X_val = X_cv.iloc[val_idx]
    y_val = y_cv.iloc[val_idx]

    # Fit regression model
    X_fit = sm.add_constant(X_fit, has_constant='add')
    X_val = sm.add_constant(X_val, has_constant='add')

    model_cv = sm.OLS(y_fit, X_fit).fit()

    # Validation prediction
    y_pred = model_cv.predict(X_val)

    mse = mean_squared_error(y_val, y_pred)
    rmse = np.sqrt(mse)

    cv_results.append({
        'Fold': fold,
        'Training Size': len(train_idx),
        'Validation Size': len(val_idx),
        'MSE': mse,
        'RMSE': rmse
    })

cv_results = pd.DataFrame(cv_results)

print("\nTime Series Cross-Validation Results")
print(cv_results.round(4).to_string(index=False))

print("\nMean CV RMSE:",
      round(cv_results['RMSE'].mean(), 4))

print("CV RMSE Standard Deviation:",
      round(cv_results['RMSE'].std(), 4))