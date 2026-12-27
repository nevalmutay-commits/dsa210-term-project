"""Time series: is there a weekly pattern in my steps, and can I forecast December?

I train on data up to 20 November and test on 5-20 December.
(21 Nov - 4 Dec has no step records, so it works as a natural train/test split.)
"""
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from common import load, daily_steps, day_type, JOB_START, STEPS_END
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG

warnings.filterwarnings("ignore")  # statsmodels prints a lot of convergence warnings

steps, s, work, travel = load()
d = daily_steps(steps, travel, "2025-08-12", STEPS_END)
full = d.reindex(pd.date_range("2025-08-12", STEPS_END))  # NaN = excluded day

TRAIN_END = pd.Timestamp("2026-11-20")
TEST_START = pd.Timestamp("2026-12-05")
train = full[:TRAIN_END]
test = full[TEST_START:].dropna()

# models need a series without gaps -> fill missing days with the median of that weekday
train = train.fillna(train.groupby(train.index.dayofweek).transform("median"))
train.index.freq = "D"

# ---- 1. autocorrelation -----------------------------------------------------------------
acf_values = acf(train, nlags=28)
conf = 1.96 / np.sqrt(len(train))
print("ACF lag 1, 7, 14:", [round(float(acf_values[k]), 3) for k in (1, 7, 14)], " 95% band ±", round(conf, 3))

# ---- 2. ADF test: is the series stationary? --------------------------------------------
adf_stat, adf_p, *_ = adfuller(train)
print(f"ADF statistic = {adf_stat:.2f}, p = {adf_p:.4f}")
if adf_p < 0.05:
    print("-> stationary, so no differencing needed (d = 0)")

# ---- 3. forecasts -----------------------------------------------------------------------
H = pd.date_range(train.index[-1] + pd.Timedelta(days=1), STEPS_END)  # 21 Nov - 20 Dec
last8 = train[-56:]  # last 8 weeks
forecasts = {}

# simple baselines
forecasts["Mean of last 8 weeks"] = pd.Series(last8.mean(), index=H)
weekday_mean = last8.groupby(last8.index.dayofweek).mean()
forecasts["Weekday average (last 8 weeks)"] = pd.Series([weekday_mean[day.dayofweek] for day in H], index=H)

forecasts["Naive (last value)"] = pd.Series(train.iloc[-1], index=H)
forecasts["Seasonal naive (same weekday, last week)"] = pd.Series(
    [train[train.index.dayofweek == day.dayofweek].iloc[-1] for day in H], index=H)

# "informed" forecast: I already know my future office days from my work schedule
since_job = train[train.index >= JOB_START]
type_mean = since_job.groupby(day_type(since_job.index, work.date).values).mean()
forecasts["Day-type average (uses known office days)"] = pd.Series(
    type_mean[day_type(H, work.date).values].values, index=H)


# ARIMA(1,0,1)  (d = 0 because of the ADF test)
arima = ARIMA(train, order=(1, 0, 1)).fit()
forecasts["ARIMA(1,0,1)"] = arima.forecast(len(H))

# SARIMA with a weekly season
sarima = SARIMAX(train, order=(1, 0, 1), seasonal_order=(1, 0, 1, 7), trend="c").fit(disp=False)
forecasts["SARIMA(1,0,1)(1,0,1,7)"] = sarima.forecast(len(H))

print("\nARIMA coefficients:")
print(arima.params.round(3))

# ---- 4. compare on the test days --------------------------------------------------------
rows = []
for name, f in forecasts.items():
    f = pd.Series(np.asarray(f), index=H)
    err = f.reindex(test.index) - test
    rows.append({"method": name, "MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean())})
results = pd.DataFrame(rows).sort_values("MAE").round(0)
print()
print(results.to_string(index=False))
results.to_csv("data/processed/forecast_accuracy.csv", index=False)

# ---- 5. figure --------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.8]})
fig.patch.set_facecolor(BG)
style(ax1)
style(ax2)

lags = range(1, 29)
colors = [ORANGE if k % 7 == 0 else BLUE for k in lags]
ax1.bar(lags, acf_values[1:], color=colors, width=0.7)
ax1.axhspan(-conf, conf, color="#e8e7e3", zorder=0)
ax1.axhline(0, color=MUTED, lw=0.8)
ax1.set_xticks([1, 7, 14, 21, 28])
ax1.set_xlabel("lag (days)", color=MUTED)
ax1.set_title("Autocorrelation of daily steps\n(orange = multiples of 7 days)", loc="left", color=INK, fontsize=11)

show = full["2026-10-01":]
ax2.plot(show.index, show.values, color=MUTED, lw=1, marker="o", ms=3, label="actual steps")
ax2.plot(full.rolling(7, min_periods=4).mean()["2026-10-01":TRAIN_END], color=INK, lw=1.5, label="7-day moving average")
best = results.iloc[0]["method"]
ax2.plot(H[H >= TEST_START], np.asarray(forecasts[best])[H >= TEST_START], color=ORANGE, lw=2, label=f"forecast: {best}")
ax2.plot(H[H >= TEST_START], np.asarray(forecasts["SARIMA(1,0,1)(1,0,1,7)"])[H >= TEST_START],
         color=BLUE, lw=1.5, ls="--", label="forecast: SARIMA")
ax2.axvspan(TRAIN_END + pd.Timedelta(days=1), TEST_START - pd.Timedelta(days=1), color="#f1f0ec")
ax2.text(TRAIN_END + pd.Timedelta(days=2), show.max() * 0.95, "no data\n(21 Nov-4 Dec)", fontsize=8.5, color=MUTED)
ax2.set_title("Forecasting December from data up to 20 November", loc="left", color=INK, fontsize=11)
ax2.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left", ncol=2)
ax2.set_ylim(0, show.max() * 1.35)

fig.tight_layout()
fig.savefig("figures/08_time_series_forecast.png", dpi=160, facecolor=BG)
