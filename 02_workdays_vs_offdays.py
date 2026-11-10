"""Office (Florya) days vs other weekdays since job start: hourly step profile + test."""
import pandas as pd
from scipy import stats
TRAVEL = set(__import__('pandas').read_csv('data/processed/travel_days.csv', parse_dates=['date']).date)  # trips abroad are excluded
from style import plt, style, BLUE, ORANGE, INK, BG, JOB_START

h = pd.read_csv("data/processed/steps_hourly.csv", parse_dates=["date"])
work = set(pd.read_csv("data/processed/work_days.csv", parse_dates=["date"]).date)
h = h[(h.date >= JOB_START) & (h.date <= "2026-11-07")]
daily = h.groupby("date").steps.sum().reindex(pd.date_range(JOB_START, "2026-11-07"), fill_value=0)
daily = daily[(daily > 300) & (daily.index.dayofweek < 5) & ~daily.index.isin(TRAVEL)]
is_work = daily.index.isin(work)

grid = (h.pivot_table(index="date", columns="hour", values="steps", aggfunc="sum")
          .reindex(index=daily.index, columns=range(24)).fillna(0))
pw, po = grid[is_work].mean(), grid[~is_work].mean()

fig, ax = plt.subplots(figsize=(10, 4.4)); fig.patch.set_facecolor(BG); style(ax)
ax.plot(pw.index, pw.values, color=ORANGE, lw=2, marker="o", ms=4, label=f"Office days (n={is_work.sum()})")
ax.plot(po.index, po.values, color=BLUE, lw=2, marker="o", ms=4, label=f"Other weekdays (n={(~is_work).sum()})")
for x, t in [(7, "commute"), (12, "lunch"), (16, "leaving")]:
    ax.annotate(t, (x, pw[x]), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(0, 24, 2), [f"{x:02d}:00" for x in range(0, 24, 2)])
ax.set_title("Average steps per hour of day (12 Aug – 7 Nov 2026)", loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
fig.tight_layout(); fig.savefig("figures/02_hourly_office_vs_other.png", dpi=160, facecolor=BG)

a, b = daily[is_work], daily[~is_work]
print(f"Office days median {a.median():.0f} | other weekdays median {b.median():.0f}")
print("Mann-Whitney U p =", round(stats.mannwhitneyu(a, b).pvalue, 3))
