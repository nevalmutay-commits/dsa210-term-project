"""Causal inference: did starting the job CAUSE me to walk less?

Treatment  T = 1 for days since the job started, 0 for days in the year before.
Outcome    Y = steps that day.
Confounders: hours of daylight (season) and weekend. Both affect my steps, and the
"since the job" days are mostly autumn days with less daylight, so the naive
before/after comparison mixes up the job with the season.

Following the Causal Inference lecture: propensity score -> matching, inverse propensity
weighting (IPW) and an outcome model, and a balance check (SMD) before and after weighting.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from common import load, daily_steps, day_type, daylight_hours, JOB_START, STEPS_END
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG

steps, s, work, travel = load()
y = daily_steps(steps, travel, pd.Timestamp(JOB_START) - pd.Timedelta(days=365), STEPS_END)
days = y.index

df = pd.DataFrame({
    "steps": y.values,
    "T": (days >= JOB_START).astype(int),
    "daylight": daylight_hours(days).values,
    "weekend": (day_type(days, work.date) == "Weekend").astype(int).values,
}, index=days)
confounders = ["daylight", "weekend"]
Y, T = "steps", "T"

# ---- 1. naive comparison ----------------------------------------------------------------
naive = df[df[T] == 1][Y].mean() - df[df[T] == 0][Y].mean()

# ---- 2. propensity score e(x) = P(T = 1 | x) with logistic regression ---------------------
ps_model = LogisticRegression().fit(df[confounders], df[T])
df["e"] = ps_model.predict_proba(df[confounders])[:, 1]
print("Propensity score range: treated", df[df[T] == 1].e.min().round(2), "-", df[df[T] == 1].e.max().round(2),
      "| control", df[df[T] == 0].e.min().round(2), "-", df[df[T] == 0].e.max().round(2))

# ---- 3. matching: each day gets the "twin" from the other group with the closest e(x) ----
def twin_finder(d):
    return KNeighborsRegressor(n_neighbors=1).fit(d[["e"]], d[Y])

tr, un = df[df[T] == 1], df[df[T] == 0]
twin_of_tr = twin_finder(un).predict(tr[["e"]])
twin_of_un = twin_finder(tr).predict(un[["e"]])
effects = np.r_[tr[Y] - twin_of_tr, twin_of_un - un[Y]]
matching = effects.mean()

# ---- 4. inverse propensity weighting --------------------------------------------------------
n = len(df)
t_, y_, e_ = df[T], df[Y], df["e"]
EY1 = (t_ * y_ / e_).sum() / n
EY0 = ((1 - t_) * y_ / (1 - e_)).sum() / n
ipw = EY1 - EY0

# ---- 5. outcome model: one regression per group, average the predicted gap ----------------
m1 = LinearRegression().fit(tr[confounders], tr[Y])
m0 = LinearRegression().fit(un[confounders], un[Y])
outcome = (m1.predict(df[confounders]) - m0.predict(df[confounders])).mean()

est = pd.DataFrame({"method": ["Naive comparison", "Matching (1-NN on propensity score)",
                               "Inverse propensity weighting", "Outcome model"],
                    "effect of job (steps/day)": [naive, matching, ipw, outcome]}).round(0)
print(est.to_string(index=False))
est.to_csv("data/processed/causal_estimates.csv", index=False)

# ---- 6. balance check: standardized mean difference (SMD) before and after weighting ------
w = np.where(df[T] == 1, 1 / df["e"], 1 / (1 - df["e"]))
def smd(col, weights):
    a, b = df[T] == 1, df[T] == 0
    m_a = np.average(df[col][a], weights=weights[a]); m_b = np.average(df[col][b], weights=weights[b])
    sd = np.sqrt((df[col][a].var() + df[col][b].var()) / 2)
    return (m_a - m_b) / sd
bal = pd.DataFrame({"before": [smd(c, np.ones(n)) for c in confounders],
                    "after weighting": [smd(c, w) for c in confounders]}, index=confounders).round(2)
print("\nBalance (SMD; |SMD| < 0.1 = balanced):\n", bal.to_string())

# ---- figure ----------------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
fig.patch.set_facecolor(BG); style(a1); style(a2)
cols = [MUTED, BLUE, BLUE, BLUE]
short = ["Naive comparison", "Matching", "Weighting (IPW)", "Outcome model"]
vals = est["effect of job (steps/day)"].values
a1.barh(short[::-1], vals[::-1], color=cols[::-1], height=0.55)
for i, v in enumerate(vals[::-1]):
    a1.text(v + 25, i, f"{v:+.0f}", va="center", ha="left", color="white", fontsize=10, fontweight="bold")
a1.axvline(0, color=INK, lw=0.8)
a1.set_xlabel("effect of the job on daily steps", color=MUTED)
a1.set_title("Effect of the job: naive vs. adjusted for daylight and weekends", loc="left", color=INK, fontsize=11)

x = np.arange(len(confounders))
a2.bar(x - 0.18, bal["before"].abs(), 0.36, color=MUTED, label="before")
a2.bar(x + 0.18, bal["after weighting"].abs(), 0.36, color=ORANGE, label="after weighting")
a2.axhline(0.1, color=INK, lw=0.8, ls="--")
a2.text(len(confounders) - 0.5, 0.12, "0.1", color=INK, fontsize=9, ha="right")
a2.set_xticks(x, ["daylight", "weekend"])
a2.set_ylabel("|SMD|", color=MUTED)
a2.set_title("Balance check", loc="left", color=INK, fontsize=11)
a2.legend(frameon=False, fontsize=9, labelcolor=INK)
fig.tight_layout()
fig.savefig("figures/11_causal_matching.png", dpi=160, facecolor=BG)
