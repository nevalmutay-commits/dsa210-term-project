"""Hypothesis testing in practice: Mann-Whitney U tests, effect sizes as a difference with a
95% confidence interval, Bonferroni correction for multiple tests, and a Kruskal-Wallis
test across the three day types."""
import numpy as np, pandas as pd
from scipy import stats
from common import load, daily_steps, day_type, hourly_grid, label_days, JOB_START, END, STEPS_END
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG

rng = np.random.default_rng(0)
steps, s, work, travel = load()

rows = []
def test(name, a, b, la, lb):
    """Mann-Whitney U (the data is skewed with outliers, see the box plot), plus the
    difference in means with a 95% confidence interval (Welch t) as the effect size."""
    p = stats.mannwhitneyu(a, b).pvalue
    ci = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    rows.append({"hypothesis": name, "group A": la, "n A": len(a), "median A": round(a.median()),
                 "group B": lb, "n B": len(b), "median B": round(b.median()),
                 "mean diff (A-B)": round(a.mean() - b.mean()),
                 "95% CI of mean diff": f"[{ci.low:.0f}, {ci.high:.0f}]",
                 "p (Mann-Whitney)": p})

# daily steps, year before vs since job (now up to 20 Dec)
d = daily_steps(steps, travel, pd.Timestamp(JOB_START) - pd.Timedelta(days=365), STEPS_END)
after = d[d.index >= JOB_START]; before = d[d.index < JOB_START]
test("Hypothesis 1: steps: since job vs year before", after, before, "since job", "year before")

# office vs school days (weekdays since job)
t = day_type(after.index, work.date)
test("Hypothesis 2: steps: office vs school days", after[t == "Office day"], after[t == "School day"], "office days", "school days")

# music minutes per day
mdays = pd.date_range(pd.Timestamp(JOB_START) - pd.Timedelta(days=365), END)
mdays = [x for x in mdays if x not in travel]
mu = s.groupby("date").minutes.sum().reindex(mdays, fill_value=0)
ma = mu[mu.index >= JOB_START]; mt = day_type(ma.index, work.date)
test("Hypothesis 3: music: office vs school days", ma[mt == "Office day"], ma[mt == "School day"], "office days", "school days")
st, mgrid = hourly_grid(steps, s, list(ma.index))
lab = label_days(list(ma.index), work.date)
office_set = set(work.date)
eve = mgrid.loc[:, 19:22].sum(axis=1)
pre = eve[lab == "Evening before office"]
base = eve[(lab == "School weekday") & ~eve.index.map(lambda x: (x - pd.Timedelta(days=1)) in office_set)]
test("Hypothesis 4: music 19-23h: evening before office vs normal school evening", pre, base, "evening before office", "normal evening")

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
