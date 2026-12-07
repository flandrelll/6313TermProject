#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import lfilter

# Load cleaned dataset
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

# Model settings
s = 24

# Regular and seasonal differencing
w = train.diff(s).diff().dropna()

w = w.to_numpy()

N = len(w)

print("Training observations:", len(train))
print("Testing observations:", len(test))
print("Differenced observations:", N)
print("Mean:", round(np.mean(w), 4))
print("Variance:", round(np.var(w), 4))

#%%
# Error Function

def calculate_error(theta, w, s=24):

    phi, seasonal_ma = theta

    # AR polynomial
    ar = np.array([1, -phi])

    # Seasonal MA polynomial
    ma = np.zeros(s + 1)

    ma[0] = 1
    ma[s] = seasonal_ma

    # Calculate prediction errors
    errors = lfilter(ar, ma, w)

    return errors

#%%
# Test Error Function

test_parameters = {
    "Initial Parameters": [0, 0],
    "Example Parameters": [0.2, -0.5],
    "Statsmodels Estimates": [0.1905, -0.9198]
}

for name, theta in test_parameters.items():

    errors = calculate_error(theta, w, s)

    sse = np.sum(errors ** 2)

    print("\n", name)
    print("Parameters:", theta)
    print("SSE:", round(sse, 4))
    print("Error Mean:", round(np.mean(errors), 4))
    print("Error Variance:", round(np.var(errors), 4))


#%%
# Jacobian Matrix

def calculate_jacobian(theta, w, s=24, delta=1e-6):

    theta = np.array(theta, dtype=float)

    errors = calculate_error(theta, w, s)

    N = len(errors)
    n_params = len(theta)

    J = np.zeros((N, n_params))

    for i in range(n_params):

        theta_new = theta.copy()
        theta_new[i] += delta

        errors_new = calculate_error(theta_new, w, s)

        J[:, i] = (errors_new - errors) / delta

    return J


# Test Jacobian
theta_initial = np.array([0.0, 0.0])

J = calculate_jacobian(theta_initial, w, s)

print("\nJacobian Matrix")
print("Shape:", J.shape)
print(J[:5].round(4))

#%%
# Levenberg-Marquardt Algorithm

def lm_algorithm(
    w,
    s=24,
    mu=0.01,
    mu_max=1e10,
    tol=1e-6,
    max_iter=100,
    delta=1e-6
):

    # Initialize parameters
    theta = np.zeros(2)

    errors = calculate_error(theta, w, s)
    sse = np.sum(errors ** 2)

    sse_history = [sse]

    converged = False

    for iteration in range(max_iter):

        # Calculate Jacobian
        J = calculate_jacobian(theta, w, s, delta)

        # Approximate Hessian and gradient
        H = J.T @ J
        g = J.T @ errors

        accepted = False

        while mu <= mu_max:

            # LM parameter update
            delta_theta = np.linalg.solve(
                H + mu * np.eye(len(theta)),
                -g
            )

            theta_new = theta + delta_theta

            # Stationarity and invertibility constraints
            if np.any(np.abs(theta_new) >= 1):

                mu *= 10
                continue

            # Calculate new errors and SSE
            errors_new = calculate_error(
                theta_new, w, s
            )

            sse_new = np.sum(errors_new ** 2)

            # Accept improved parameters
            if np.isfinite(sse_new) and sse_new < sse:

                theta = theta_new
                errors = errors_new
                sse = sse_new

                sse_history.append(sse)

                mu = max(mu / 10, 1e-12)

                accepted = True

                break

            else:

                mu *= 10

        if not accepted:

            print("No improving update found.")
            break

        print(
            f"Iteration {iteration + 1}: "
            f"SSE = {sse:.4f}, "
            f"Theta = {theta.round(6)}"
        )

        # Convergence check
        if np.linalg.norm(delta_theta) < tol:

            converged = True
            print("\nLM Algorithm Converged.")
            break

    return theta, errors, sse_history, converged


#%%
# Run LM Parameter Estimation

theta_lm, lm_errors, sse_history, converged = (
    lm_algorithm(w, s)
)

lm_sse = np.sum(lm_errors ** 2)

print("\nFinal LM Estimation Results")

print("Converged:", converged)
print("AR(1):", round(theta_lm[0], 6))
print("Seasonal MA(1):", round(theta_lm[1], 6))

print("Initial SSE:", round(sse_history[0], 4))
print("Final SSE:", round(lm_sse, 4))

print("Error Mean:", round(np.mean(lm_errors), 6))
print("Error Variance:", round(np.var(lm_errors), 6))

print("Accepted Updates:", len(sse_history) - 1)


#%%
# SSE Convergence Plot

plt.figure(figsize=(10, 5))

plt.plot(
    range(len(sse_history)),
    sse_history,
    marker="o",
    label="SSE"
)

plt.title("Levenberg-Marquardt SSE Convergence")
plt.xlabel("Accepted Iteration")
plt.ylabel("Sum of Squared Errors")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

#%%
# Estimated Error Variance

N = len(w)
n_params = len(theta_lm)

sigma2_lm = lm_sse / (N - n_params)

print("\nEstimated Error Variance")
print("Number of Observations:", N)
print("Number of Parameters:", n_params)
print("Degrees of Freedom:", N - n_params)
print("Estimated Error Variance:", round(sigma2_lm, 6))

#%%
# Parameter Covariance Matrix

J_final = calculate_jacobian(
    theta_lm, w, s
)

H_final = J_final.T @ J_final

cov_theta = sigma2_lm * np.linalg.inv(H_final)

print("\nFinal Jacobian Shape:")
print(J_final.shape)

print("\nApproximate Hessian Matrix:")
print(H_final.round(6))

print("\nParameter Covariance Matrix:")
print(cov_theta.round(8))

print("\nHessian Condition Number:")
print(round(np.linalg.cond(H_final), 4))

#%%
# Parameter Confidence Intervals

standard_errors = np.sqrt(
    np.diag(cov_theta)
)

confidence_level = 0.95
z = 1.96

ci_lower = theta_lm - z * standard_errors
ci_upper = theta_lm + z * standard_errors

parameter_table = pd.DataFrame({
    "Parameter": ["AR(1)", "Seasonal MA(1)"],
    "Estimate": theta_lm,
    "Standard Error": standard_errors,
    "Lower 95% CI": ci_lower,
    "Upper 95% CI": ci_upper,
    "Significant": (
        (ci_lower > 0) | (ci_upper < 0)
    )
})

print("\nLM Parameter Confidence Intervals")
print(parameter_table.round(6).to_string(index=False))

#%%
# AR and MA Roots

phi, seasonal_ma = theta_lm

# Polynomial coefficients in ascending powers of B
ar_poly = np.array([1, -phi])

ma_poly = np.zeros(s + 1)
ma_poly[0] = 1
ma_poly[s] = seasonal_ma

# np.roots requires descending powers
ar_roots = np.roots(ar_poly[::-1])
ma_roots = np.roots(ma_poly[::-1])

ar_magnitude = np.abs(ar_roots)
ma_magnitude = np.abs(ma_roots)

print("\nAR Roots:")
print(ar_roots.round(6))

print("\nMA Roots:")
print(ma_roots.round(6))

print("\nMinimum AR Root Magnitude:")
print(round(ar_magnitude.min(), 6))

print("\nMinimum MA Root Magnitude:")
print(round(ma_magnitude.min(), 6))

print("\nStationary AR Component:",
      np.all(ar_magnitude > 1))

print("Invertible MA Component:",
      np.all(ma_magnitude > 1))

# Pole-zero cancellation check
root_distances = np.abs(
    ar_roots[:, None] - ma_roots[None, :]
)

min_distance = root_distances.min()

print("\nMinimum AR-MA Root Distance:")
print(round(min_distance, 6))

print("Near Pole-Zero Cancellation:",
      min_distance < 1e-3)

#%%
# LM vs. Statsmodels Comparison

theta_sm = np.array([
    0.1905,
    -0.9198
])

sm_errors = calculate_error(
    theta_sm, w, s
)

sm_sse = np.sum(sm_errors ** 2)

estimation_comparison = pd.DataFrame({
    "Parameter": [
        "AR(1)",
        "Seasonal MA(1)",
        "Estimated Error Variance",
        "Conditional SSE"
    ],
    "LM": [
        theta_lm[0],
        theta_lm[1],
        sigma2_lm,
        lm_sse
    ],
    "Statsmodels": [
        theta_sm[0],
        theta_sm[1],
        15.5590,
        sm_sse
    ]
})

estimation_comparison["Absolute Difference"] = np.abs(
    estimation_comparison["LM"]
    - estimation_comparison["Statsmodels"]
)

print("\nLM vs. Statsmodels Comparison")
print(estimation_comparison.round(6).to_string(index=False))