"""Spotify listening: before vs after job start, and office days vs other weekdays."""
import pandas as pd
from scipy import stats
TRAVEL = set(__import__('pandas').read_csv('data/processed/travel_days.csv', parse_dates=['date']).date)  # trips abroad are excluded
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG, JOB_START

s = pd.read_csv("data/processed/spotify_plays.csv", parse_dates=["ts_local"], low_memory=False)
s = s[s.kind == "music"].copy()
s["date"], s["hour"], s["minutes"] = s.ts_local.dt.normalize(), s.ts_local.dt.hour, s.ms_played / 60000
work = set(pd.read_csv("data/processed/work_days.csv", parse_dates=["date"]).date)

from common import END   # music data now reaches 22 Dec 2026
days = pd.date_range(pd.Timestamp(JOB_START) - pd.Timedelta(days=365), END)
d = s.groupby("date").minutes.sum().reindex(days, fill_value=0).to_frame()
d["after"] = d.index >= JOB_START
d["weekday"] = d.index.dayofweek < 5
d["office"] = d.index.isin(work)
d = d[~d.index.isin(TRAVEL)]

before = d[~d.after & d.weekday].minutes
other = d[d.after & d.weekday & ~d.office].minutes
office = d[d.after & d.office].minutes

# hourly profile since job start (weekdays)
s2 = s[s.date.isin(d[d.after & d.weekday].index)]
s2 = s2.assign(office=s2.date.isin(work))
prof = s2.groupby(["office", "hour"]).minutes.sum().unstack(0).reindex(range(24)).fillna(0)
prof[True] /= len(office); prof[False] /= len(other)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.7, 1]})
fig.patch.set_facecolor(BG); style(a1); style(a2)
a1.plot(prof.index, prof[True], color=ORANGE, lw=2, marker="o", ms=4, label=f"Office days (n={len(office)})")
a1.plot(prof.index, prof[False], color=BLUE, lw=2, marker="o", ms=4, label=f"School days (n={len(other)})")
for x, t in [(7, "morning\ncommute"), (17, "evening\ncommute")]:
    a1.annotate(t, (x, prof.loc[x, True]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=INK)
a1.set_xticks(range(0, 24, 2), [f"{x:02d}:00" for x in range(0, 24, 2)])
a1.set_ylim(0, prof.values.max() * 1.3)
a1.set_title("Minutes of music per hour (since job start)", loc="left", color=INK, fontsize=12)
a1.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")

groups = [("Weekdays,\nyear before job", before, BLUE), ("School days,\nsince job", other, BLUE), ("Office days", office, ORANGE)]
bars = a2.bar(range(3), [g.median() for _, g, _ in groups], 0.6, color=[c for *_, c in groups])
for b, (_, g, _) in zip(bars, groups):
    a2.annotate(f"{g.median():.0f} min", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 4),
                textcoords="offset points", ha="center", fontsize=9, color=INK)
a2.set_xticks(range(3), [n for n, *_ in groups], fontsize=9)
a2.set_title("Median minutes of music per day", loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig("figures/03_music_commute.png", dpi=160, facecolor=BG)

print(f"Median min/day | weekdays before: {before.median():.0f} | other weekdays after: {other.median():.0f} | office days: {office.median():.0f}")
print("Before vs after (all days) p =", f"{stats.mannwhitneyu(d[d.after].minutes, d[~d.after].minutes).pvalue:.1e}")
print("Office vs other weekdays   p =", f"{stats.mannwhitneyu(office, other).pvalue:.1e}")
print("Share of office-day listening in commute hours (06-08, 16-19):",
      f"{prof.loc[[6,7,8,16,17,18], True].sum() / prof[True].sum():.0%}")
