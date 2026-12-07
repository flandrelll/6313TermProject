DATS 6313 Final Term Project
Forecasting Day-Ahead Electricity Prices in the Germany-Luxembourg Electricity Market
Ruofei (Sophia) Du, The George Washington University, Fall 2026

1. Requirements
   Python 3 with the following packages:
   numpy, pandas, matplotlib, seaborn, scipy, statsmodels, scikit-learn, xarray, netCDF4

2. Files
   code/1_Data_Preprocessing.py   Merge OPSD electricity data with ERA5 temperature, clean and save the dataset
   code/02_Exploratory_Analysis.py Descriptive statistics, ACF/PACF, correlation, stationarity tests, STL decomposition
   code/3_Forcast_Project.py      Average, naive, drift, SES and Holt-Winters forecasts
   code/4_Feature_Selection.py    SVD, VIF, PCA, backward/HAC feature selection, MLR, time series cross-validation
   code/5_Arima_SARIMA.py         GPAC, ARMA/ARIMA/SARIMA candidates and validation comparison
   code/6_LM_Estimation.py        Levenberg-Marquardt estimation of the selected SARIMA
   code/7_Box_Jenkins.py          Box-Jenkins identification, estimation and diagnostics (Q, S, zero-pole)
   code/8_Final_Forecast.py       BJ-8 forecast function, fixed-origin and rolling 24-hour comparisons
   code/DE_LU_electricity_weather_cleaned.csv   Cleaned hourly dataset (17,538 observations)

3. How to run
   Run the scripts from the code/ directory in this order:
   1 -> 02 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8
   The cleaned dataset is included, so scripts 02-8 can be run directly.
   Script 1 is only needed to rebuild the cleaned dataset from the raw data. It expects a raw/ folder next to
   the script containing time_series_60min_singleindex.csv (Open Power System Data, version 2020-10-06) and the
   three ERA5 2 m temperature NetCDF files for 2018, 2019 and 2020.

4. Report
   main.tex compiles with pdfLaTeX (run twice). Section files are in sections/, figures in figures/.
