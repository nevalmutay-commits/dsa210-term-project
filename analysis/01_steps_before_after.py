"""Daily steps before vs after starting the job at THY (12 Aug 2026)."""
import pandas as pd
from scipy import stats
TRAVEL = set(__import__('pandas').read_csv('data/processed/travel_days.csv', parse_dates=['date']).date)  # trips abroad are excluded
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG, JOB_START

START = pd.Timestamp(JOB_START)
h = pd.read_csv("data/processed/steps_hourly.csv", parse_dates=["date"])
from common import daily_steps, STEPS_END
daily = daily_steps(h, TRAVEL, "2025-08-01", STEPS_END)   # drops phone-not-carried days, trips abroad, recording gap
weekly = daily.reindex(pd.date_range("2025-08-01", STEPS_END)).rolling(7, min_periods=4).mean()

days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
year = daily[daily.index >= START - pd.Timedelta(days=365)]
wd = year.groupby([year.index >= START, year.index.day_name()]).median().unstack(0).reindex(days)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.7, 1]})
fig.patch.set_facecolor(BG); style(a1); style(a2)
a1.plot(weekly.index, weekly.values, color=BLUE, lw=2)
a1.axvline(START, color=MUTED, lw=1, ls="--")
a1.text(START, weekly.max() * 0.97, "  Started job at THY\n  (12 Aug 2026)", color=INK, fontsize=9, va="top")
a1.set_title("Daily steps (7-day rolling mean)", loc="left", color=INK, fontsize=12); a1.set_ylim(0)
x, w = range(7), 0.38
a2.bar([i - w/2 - 0.01 for i in x], wd[False], w, color=BLUE, label="Year before job")
a2.bar([i + w/2 + 0.01 for i in x], wd[True], w, color=ORANGE, label="Since job start")
a2.set_xticks(list(x), [d[:3] for d in days]); a2.set_ylim(0, wd.values.max() * 1.3)
a2.set_title("Median steps by weekday", loc="left", color=INK, fontsize=12)
a2.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig("figures/01_steps_before_after.png", dpi=160, facecolor=BG)

b, a = year[year.index < START], year[year.index >= START]
print(f"Before: median {b.median():.0f} steps/day (n={len(b)}) | After: median {a.median():.0f} (n={len(a)})")
print("Mann-Whitney U p =", round(stats.mannwhitneyu(a, b).pvalue, 4))

# Seasonality check: compare with the SAME calendar window one year earlier
same_last_year = daily[(daily.index >= START - pd.Timedelta(days=365)) & (daily.index <= pd.Timestamp("2025-12-20"))]
print(f"Same months last year (12 Aug - 20 Dec 2025): median {same_last_year.median():.0f} (n={len(same_last_year)}) "
      f"vs this year {a.median():.0f}; Mann-Whitney U p = {stats.mannwhitneyu(a, same_last_year).pvalue:.4f}")
