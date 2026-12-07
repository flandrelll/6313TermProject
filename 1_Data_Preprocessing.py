#%%
import pandas as pd
import xarray as xr
from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "raw"
DATA_DIR = ROOT_DIR

#%%
# Load electricity data
df = pd.read_csv(
    RAW_DIR / "time_series_60min_singleindex.csv",
    parse_dates=["utc_timestamp"]
)

df = df.set_index("utc_timestamp").sort_index()

#%%
# Select electricity variables
price_col = "DE_LU_price_day_ahead"

start = df[price_col].first_valid_index()
end = df[price_col].last_valid_index()

electricity = df.loc[
    start:end,
    [
        "DE_LU_price_day_ahead",
        "DE_LU_load_actual_entsoe_transparency",
        "DE_LU_wind_generation_actual",
        "DE_LU_solar_generation_actual"
    ]
].copy()

print("Electricity shape:", electricity.shape)

#%%
# Process ERA5 temperature data
files = [
    "e829b6dd32d3e9940f0155dfe524bc45.nc",  # 2018
    "45553ce881cc32d5313fa86e31196660.nc",  # 2019
    "346af61c06c82ce59bd9d227e1211ec9.nc"   # 2020
]

temp_list = []

for file in files:

    with xr.open_dataset(RAW_DIR / file) as ds:

        # Calculate regional average temperature
        temp = ds["t2m"].mean(
            dim=["latitude", "longitude"]
        )

        # Convert Kelvin to Celsius
        temp = temp - 273.15

        # Convert to DataFrame
        temp_df = pd.DataFrame(
            {"temperature": temp.values},
            index=pd.to_datetime(
                ds["valid_time"].values,
                utc=True
            )
        )

        temp_list.append(temp_df)

# Combine three years
temperature = pd.concat(temp_list).sort_index()

#%%
# Align the time period
temperature = temperature.loc[start:end]

print("Electricity start:", electricity.index.min())
print("Electricity end:", electricity.index.max())

print("Temperature start:", temperature.index.min())
print("Temperature end:", temperature.index.max())

print("Electricity shape:", electricity.shape)
print("Temperature shape:", temperature.shape)

#%%
# Merge electricity and temperature data
final_df = electricity.join(
    temperature,
    how="inner"
)

final_df.index.name = "utc_timestamp"

print("Merged dataset shape:", final_df.shape)

print("\nMissing values before cleaning:")
print(final_df.isna().sum())

# Save merged dataset
final_df.to_csv(
    DATA_DIR / "DE_LU_electricity_weather_merged.csv"
)

#%%
# Handle missing values
clean_df = final_df.interpolate(method="time")

# Remove remaining missing rows
clean_df = clean_df.dropna()

print("\nFinal dataset shape:", clean_df.shape)

print("\nMissing values after cleaning:")
print(clean_df.isna().sum())

#%%
# Validate cleaned dataset
assert clean_df.notna().all().all(), \
    "Missing values detected"

assert clean_df.index.is_unique, \
    "Duplicate timestamps detected"

assert clean_df.index.is_monotonic_increasing, \
    "Timestamps are not sorted"

assert (
    clean_df.index.to_series().diff().dropna()
    == pd.Timedelta(hours=1)
).all(), "Irregular hourly intervals detected"

print("\nData validation passed.")

#%%
# Save cleaned dataset
clean_df.to_csv(
    DATA_DIR / "DE_LU_electricity_weather_cleaned.csv"
)

print("Cleaned dataset saved.")