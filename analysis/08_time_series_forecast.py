"""Time series: is there a weekly rhythm in my steps, and can I forecast December
from data up to 20 November? (21 Nov - 4 Dec has no step records, so it is a natural
train/test split.) ADF test and AR models (= ARIMA(p,0,0)) are fitted by hand with least squares,
so no extra package is needed."""
import itertools, numpy as np, pandas as pd
from common import load, daily_steps, day_type, JOB_START, STEPS_END
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG

steps, s, work, travel = load()
d = daily_steps(steps, travel, "2025-08-12", STEPS_END)
full = d.reindex(pd.date_range("2025-08-12", STEPS_END))           # NaN = excluded day
TRAIN_END, TEST_START = pd.Timestamp("2026-11-20"), pd.Timestamp("2026-12-05")
train, test = full[:TRAIN_END], full[TEST_START:].dropna()

# ---- autocorrelation (ACF) on the gap-filled series -------------------------------------
filled = train.fillna(train.groupby(train.index.dayofweek).transform("median"))
x = filled.values - filled.values.mean()
acf = [1.0] + [np.corrcoef(x[:-k], x[k:])[0, 1] for k in range(1, 29)]
conf = 1.96 / np.sqrt(len(x))
print("ACF lag 1, 7, 14:", [round(acf[k], 3) for k in (1, 7, 14)], " 95% band ±", round(conf, 3))

# ---- forecasting methods (all fitted on data up to 20 Nov only) -------------------------
H = pd.date_range(TEST_START, STEPS_END)
recent = filled[-56:]                                               # last 8 weeks
fc = {}
fc["Mean of last 8 weeks"] = pd.Series(recent.mean(), index=H)
fc["Seasonal naive (same weekday, last week)"] = pd.Series([filled[filled.index.dayofweek == h.dayofweek].iloc[-1] for h in H], index=H)
wk = recent.groupby(recent.index.dayofweek).mean()
fc["Weekday average (last 8 weeks)"] = pd.Series([wk[h.dayofweek] for h in H], index=H)

def holt_winters(y, a, b, g, m=7, h=0):
    lvl, tr = y[:m].mean(), (y[m:2*m].mean() - y[:m].mean()) / m
    sea = list(y[:m] - lvl); fitted = []
    for t in range(len(y)):
        st = sea[t % m] if t < m else sea[-m]
        fitted.append(lvl + tr + st)
        new_l = a*(y[t] - st) + (1-a)*(lvl + tr)
        tr = b*(new_l - lvl) + (1-b)*tr; lvl = new_l
        sea.append(g*(y[t] - lvl) + (1-g)*st)
    out = [lvl + (k+1)*tr + sea[-m + (k % m)] for k in range(h)]
    return np.array(fitted), np.array(out)

y = filled[filled.index >= pd.Timestamp(JOB_START) - pd.Timedelta(days=120)].values
grid = itertools.product([0.05, 0.1, 0.2, 0.3], [0.0, 0.01, 0.05], [0.05, 0.1, 0.3])
best = min(grid, key=lambda p: np.mean((y[14:] - holt_winters(y, *p)[0][14:])**2))
steps_ahead = (H[-1] - filled.index[-1]).days
_, out = holt_winters(y, *best, h=steps_ahead)
fc["Holt-Winters (additive, weekly)"] = pd.Series(out[-len(H):], index=H)
print("Holt-Winters parameters (alpha, beta, gamma):", best)

# ---- ADF stationarity test (constant, 7 lagged differences), computed with OLS -----------
def ols(X, yv):
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    s2 = resid @ resid / (len(yv) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return beta, se

z = filled.values; dz = np.diff(z); P = 7
X = np.column_stack([np.ones(len(dz) - P), z[P:-1]] + [dz[P-k:-k] for k in range(1, P + 1)])
beta, se = ols(X, dz[P:])
adf_t = beta[1] / se[1]
print(f"ADF statistic = {adf_t:.2f} (5% critical value -2.87) ->",
      "stationary: no differencing needed (d = 0)" if adf_t < -2.87 else "not stationary")

# ---- AR models = ARIMA(p,0,0), fitted by least squares, forecast recursively ------------
def ar_forecast(series, lags, h):
    v = series.values; m = max(lags)
    X = np.column_stack([np.ones(len(v) - m)] + [v[m-k:len(v)-k] for k in lags])
    b, _ = ols(X, v[m:])
    hist = list(v)
    for _ in range(h):
        hist.append(b[0] + sum(bk * hist[-k] for bk, k in zip(b[1:], lags)))
    return np.array(hist[-h:]), b

for name, lags in {"AR(1) = ARIMA(1,0,0)": [1],
                   "Seasonal AR, lags 1 and 7 (SARIMA-like)": [1, 7],
                   "AR(7) = ARIMA(7,0,0)": list(range(1, 8))}.items():
    out_ar, b = ar_forecast(filled, lags, steps_ahead)
    fc[name] = pd.Series(out_ar[-len(H):], index=H)
    print(name, "coefficients:", np.round(b[1:], 3))

# "informed" forecast: I already know my future office days from my work schedule
since = filled[filled.index >= JOB_START]; t_since = day_type(since.index, work.date)
means = since.groupby(t_since.values).mean()
fc["Day-type average (uses known office days)"] = pd.Series(means[day_type(H, work.date).values].values, index=H)

rows = []
for k, f in fc.items():
    e = (f.reindex(test.index) - test)
    rows.append({"method": k, "MAE": e.abs().mean(), "RMSE": (e**2).mean()**0.5})
res = pd.DataFrame(rows).sort_values("MAE").round(0); print(res.to_string(index=False))
res.to_csv("data/processed/forecast_accuracy.csv", index=False)

# ---- figure ------------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.8]})
fig.patch.set_facecolor(BG); style(a1); style(a2)
a1.bar(range(1, 29), acf[1:], color=[ORANGE if k % 7 == 0 else BLUE for k in range(1, 29)], width=0.7)
a1.axhspan(-conf, conf, color="#e8e7e3", zorder=0); a1.axhline(0, color=MUTED, lw=0.8)
a1.set_xticks([1, 7, 14, 21, 28]); a1.set_xlabel("lag (days)", color=MUTED)
a1.set_title("Autocorrelation of daily steps\n(orange = multiples of 7 days)", loc="left", color=INK, fontsize=11)
show = full["2026-10-01":]
a2.plot(show.index, show.values, color=MUTED, lw=1, marker="o", ms=3, label="actual steps")
a2.plot(full.rolling(7, min_periods=4).mean()["2026-10-01":TRAIN_END], color=INK, lw=1.5, label="7-day moving average")
best_name = res.iloc[0]["method"]
a2.plot(fc[best_name].index, fc[best_name].values, color=ORANGE, lw=2, label=f"forecast: {best_name}")
a2.plot(fc["Holt-Winters (additive, weekly)"], color=BLUE, lw=1.5, ls="--", label="forecast: Holt-Winters")
a2.axvspan(TRAIN_END + pd.Timedelta(days=1), TEST_START - pd.Timedelta(days=1), color="#f1f0ec")
a2.text(TRAIN_END + pd.Timedelta(days=2), show.max()*0.95, "no data\n(21 Nov-4 Dec)", fontsize=8.5, color=MUTED)
a2.set_title("Forecasting December from data up to 20 November", loc="left", color=INK, fontsize=11)
a2.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left", ncol=2)
a2.set_ylim(0, show.max() * 1.35)
fig.tight_layout(); fig.savefig("figures/08_time_series_forecast.png", dpi=160, facecolor=BG)
