"""An office day is really a 36-hour cycle: drive to my cousin's the evening before,
drive to Florya in the morning, mall after work, long drive back to campus at night."""
import pandas as pd
from common import load, hourly_grid, label_days, JOB_START, END
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG

steps, s, work, travel = load()
days = [d for d in pd.date_range(JOB_START, END) if d not in travel and steps[steps.date == d].steps.sum() > 300]
st, mu = hourly_grid(steps, s, days)
lab = label_days(days, work.date)

# 36-hour window: 12:00 the day before -> 24:00 on the day itself
def window(mat, targets):
    rows = []
    for d in targets:
        prev = d - pd.Timedelta(days=1)
        if prev in mat.index:
            rows.append(list(mat.loc[prev, 12:23]) + list(mat.loc[d]))
    return pd.DataFrame(rows).mean(), len(rows)

office = [d for d in days if lab[d] == "Office day"]
# baseline: school weekdays whose previous day was NOT an office day (otherwise the evening
# drive back to campus would show up in the "previous evening" part of the baseline)
office_set = set(work.date)
school = [d for d in days if lab[d] == "School weekday" and (d - pd.Timedelta(days=1)) not in office_set]
mo, n_o = window(mu, office); ms, n_s = window(mu, school)
so, _ = window(st, office);   ss, _ = window(st, school)
x = range(36); ticks = list(range(0, 36, 3)); tlab = [f"{(12 + t) % 24:02d}:00" for t in ticks]

fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True); fig.patch.set_facecolor(BG)
for a in (a1, a2): style(a); a.axvspan(12, 36, color="#f1f0ec", zorder=0)
a1.plot(x, mo, color=ORANGE, lw=2, label=f"Office day (n={n_o})"); a1.plot(x, ms, color=BLUE, lw=2, label=f"Ordinary school weekday (n={n_s})")
a2.plot(x, so, color=ORANGE, lw=2); a2.plot(x, ss, color=BLUE, lw=2)
a1.set_title("Music (minutes per hour)", loc="left", color=INK, fontsize=12)
a2.set_title("Steps per hour", loc="left", color=INK, fontsize=12)
a1.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
notes = [(8, "drive to cousin's\n(Kağıthane)"), (19, "drive to\nFlorya"), (29, "mall"), (32.5, "drive back\nto campus")]
top = mo.max() * 1.25; a1.set_ylim(0, top * 1.15)
for xx, t in notes: a1.annotate(t, (xx, top), ha="center", va="bottom", fontsize=8.5, color=INK)
a1.text(12.3, 0.5, "the day itself →", fontsize=8.5, color=MUTED)
a2.set_xticks(ticks, tlab); a2.set_xlabel("previous day 12:00  →  day itself 24:00", color=MUTED)
fig.suptitle("A typical office day is a 36-hour cycle", x=0.01, ha="left", color=INK, fontsize=14)
fig.tight_layout(); fig.savefig("figures/04_office_day_cycle.png", dpi=160, facecolor=BG)

# commute durations from Spotify + turnstile
rows = []
for _, w in work.iterrows():
    d = s[s.date == w.date]
    am = d[(d.hour >= 5) & (d.ts_local < w.first_in)].ts_local
    m = (w.first_in - am.min()).total_seconds() / 60 if len(am) else None
    ev = d[d.ts_local >= w.date + pd.Timedelta(hours=19)].sort_values("ts_local")
    if len(ev):  # first evening session = plays with < 20 min gaps
        end = ev.ts_local.iloc[0]
        for t in ev.ts_local.iloc[1:]:
            if (t - end).total_seconds() > 1500: break   # >25 min silence = session over
            end = t
        e = (end - ev.ts_local.iloc[0]).total_seconds() / 60 + 3
    else: e = None
    e = e if e and e >= 30 else None          # short bursts are not the drive home
    rows.append({"date": w.date.date(), "morning_drive_min": m, "evening_drive_min": e})
c = pd.DataFrame(rows)
c["morning_drive_min"] = c.morning_drive_min.where(c.morning_drive_min.between(15, 120))
c.round(0).to_csv("data/processed/commutes.csv", index=False)
print(f"Morning drive (Kağıthane→Florya): median {c.morning_drive_min.median():.0f} min (n={c.morning_drive_min.notna().sum()})")
print(f"Evening drive back to campus:     median {c.evening_drive_min.median():.0f} min (n={c.evening_drive_min.notna().sum()})")
pre_eve = mu.loc[[d for d in days if lab[d] == 'Evening before office'], 19:22].sum(axis=1)
sch_eve = mu.loc[[d for d in days if lab[d] == 'School weekday'], 19:22].sum(axis=1)
from scipy import stats
print(f"Music 19-23h: evening before office {pre_eve.median():.0f} min vs school weekday {sch_eve.median():.0f} min, p={stats.mannwhitneyu(pre_eve, sch_eve).pvalue:.1e}")
