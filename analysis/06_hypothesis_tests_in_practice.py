"""Hypothesis testing 'in practice': effect sizes, bootstrap confidence intervals,
Bonferroni correction for multiple tests, normality checks and a Kruskal-Wallis test
across the three day types. Uses step data up to 20 Dec 2026 and music up to 7 Nov 2026."""
import numpy as np, pandas as pd
from scipy import stats
from common import load, daily_steps, day_type, hourly_grid, label_days, JOB_START, END, STEPS_END
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG

rng = np.random.default_rng(0)
steps, s, work, travel = load()

def cohens_d(a, b):
    sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
    return (a.mean() - b.mean()) / sp

def rank_biserial(a, b):
    u = stats.mannwhitneyu(a, b).statistic
    return 2*u/(len(a)*len(b)) - 1

def boot_ci(a, b, n=5000):
    da = rng.choice(a.values, (n, len(a))); db = rng.choice(b.values, (n, len(b)))
    diff = np.median(da, 1) - np.median(db, 1)
    return np.percentile(diff, [2.5, 97.5])

rows = []
def test(name, a, b, la, lb):
    p = stats.mannwhitneyu(a, b).pvalue
    lo, hi = boot_ci(a, b)
    rows.append({"hypothesis": name, "group A": la, "n A": len(a), "median A": round(a.median()),
                 "group B": lb, "n B": len(b), "median B": round(b.median()),
                 "median diff (A-B)": round(a.median()-b.median()), "95% bootstrap CI": f"[{lo:.0f}, {hi:.0f}]",
                 "Cohen's d": round(cohens_d(a, b), 2), "rank-biserial r": round(rank_biserial(a, b), 2),
                 "p (Mann-Whitney)": p,
                 "Shapiro p (A, B)": f"{stats.shapiro(a).pvalue:.3f}, {stats.shapiro(b).pvalue:.3f}"})

# daily steps, year before vs since job (now up to 20 Dec)
d = daily_steps(steps, travel, pd.Timestamp(JOB_START) - pd.Timedelta(days=365), STEPS_END)
after = d[d.index >= JOB_START]; before = d[d.index < JOB_START]
test("H1 steps: since job vs year before", after, before, "since job", "year before")

# office vs school days (weekdays since job)
t = day_type(after.index, work.date)
test("H2 steps: office vs school days", after[t == "Office day"], after[t == "School day"], "office days", "school days")

# music (Spotify ends 7 Nov until the refreshed export arrives)
mdays = pd.date_range(pd.Timestamp(JOB_START) - pd.Timedelta(days=365), END)
mdays = [x for x in mdays if x not in travel]
mu = s.groupby("date").minutes.sum().reindex(mdays, fill_value=0)
ma = mu[mu.index >= JOB_START]; mt = day_type(ma.index, work.date)
test("H3 music: office vs school days", ma[mt == "Office day"], ma[mt == "School day"], "office days", "school days")
st, mgrid = hourly_grid(steps, s, list(ma.index))
lab = label_days(list(ma.index), work.date)
office_set = set(work.date)
eve = mgrid.loc[:, 19:22].sum(axis=1)
pre = eve[lab == "Evening before office"]
base = eve[(lab == "School weekday") & ~eve.index.map(lambda x: (x - pd.Timedelta(days=1)) in office_set)]
test("H4 music 19-23h: evening before office vs normal school evening", pre, base, "evening before office", "normal evening")

res = pd.DataFrame(rows)
m = len(res)
res["p (Bonferroni)"] = (res["p (Mann-Whitney)"] * m).clip(upper=1)
res["significant at 0.05 after Bonferroni"] = res["p (Bonferroni)"] < 0.05
for c in ["p (Mann-Whitney)", "p (Bonferroni)"]: res[c] = res[c].map(lambda v: f"{v:.2g}")
res.to_csv("data/processed/hypothesis_results.csv", index=False)
print(res.to_string())

# Kruskal-Wallis across the three day types (steps since job)
groups = {k: after[t == k] for k in ["Office day", "School day", "Weekend"]}
kw = stats.kruskal(*groups.values())
print(f"\nKruskal-Wallis (steps by day type): H = {kw.statistic:.2f}, p = {kw.pvalue:.3g}")
for k, g in groups.items(): print(f"  {k}: n={len(g)}, median={g.median():.0f}")

# figure: distributions per day type (box + points) -> shows skew & outliers
fig, ax = plt.subplots(figsize=(9, 4.6)); fig.patch.set_facecolor(BG); style(ax)
cols = {"Office day": ORANGE, "School day": BLUE, "Weekend": MUTED}
for i, (k, g) in enumerate(groups.items()):
    ax.boxplot(g, positions=[i], widths=0.45, showfliers=False, medianprops=dict(color=INK, lw=2),
               boxprops=dict(color=cols[k]), whiskerprops=dict(color=cols[k]), capprops=dict(color=cols[k]))
    ax.scatter(i + rng.uniform(-0.15, 0.15, len(g)), g, s=14, color=cols[k], alpha=0.6, zorder=3)
ax.set_xticks(range(3), [f"{k}\n(n={len(g)})" for k, g in groups.items()])
ax.set_ylabel("steps per day", color=MUTED)
ax.set_title(f"Daily steps by day type since the job (Kruskal-Wallis p = {kw.pvalue:.2g})", loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig("figures/06_steps_by_day_type.png", dpi=160, facecolor=BG)
