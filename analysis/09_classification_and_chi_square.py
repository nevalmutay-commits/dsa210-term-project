"""Supervised learning II: compare four classifiers on two tasks, plus a chi-square test.
Task A: is today an office day?  (easy: the morning commute gives it away)
Task B: will TOMORROW be an office day, judging only from TODAY's data?  (harder)"""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, cohen_kappa_score
from common import load, hourly_grid, day_type, JOB_START, END
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG

steps, s, work, travel = load()
days = [d for d in pd.date_range(JOB_START, END) if d not in travel and steps[steps.date == d].steps.sum() > 300]
st, mu = hourly_grid(steps, s, days)
blocks = lambda m, n: pd.DataFrame({f"{n}_{h:02d}-{h+4:02d}": m.loc[:, h:h+3].sum(axis=1) for h in range(0, 24, 4)})
X = np.log1p(pd.concat([blocks(st, "steps"), blocks(mu, "music")], axis=1))
office = set(work.date)
yA = np.array([d in office for d in days]).astype(int)
yB = np.array([(d + pd.Timedelta(days=1)) in office for d in days]).astype(int)

models = {"Logistic regression": LogisticRegression(max_iter=1000),
          "k-NN (k=5)": KNeighborsClassifier(5),
          "Decision tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=0),
          "Random forest": RandomForestClassifier(300, random_state=0)}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
rows, cms = [], {}
for task, y in [("A: office day today", yA), ("B: office day tomorrow", yB)]:
    for name, m in models.items():
        p = cross_val_predict(make_pipeline(StandardScaler(), m), X, y, cv=cv)
        rows.append({"task": task, "model": name, "accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
                     "recall": recall_score(y, p), "F1": f1_score(y, p),
                     "Cohen's kappa": cohen_kappa_score(y, p)})
        cms[(task, name)] = confusion_matrix(y, p)
    rows.append({"task": task, "model": "Majority-class baseline", "accuracy": max(y.mean(), 1 - y.mean()),
                 "precision": 0, "recall": 0, "F1": 0, "Cohen's kappa": 0})
res = pd.DataFrame(rows).round(2); print(res.to_string(index=False))
res.to_csv("data/processed/classification_results.csv", index=False)
bestB = res[res.task.str.startswith("B") & (res.model != "Majority-class baseline")].sort_values("F1").iloc[-1].model
rf = RandomForestClassifier(300, random_state=0).fit(X, yB)
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
print("Task B random-forest importances (top 4):\n", imp.tail(4).round(3).to_string())

# ---- chi-square: day type x "listened to music between 06:00 and 09:00" -------------------
t = day_type(pd.DatetimeIndex(days), work.date)
morning = (mu.loc[:, 6:8].sum(axis=1) > 1).map({True: "music 06-09", False: "no music 06-09"})
tab = pd.crosstab(t.values, morning.values); chi2, p, dof, exp = stats.chi2_contingency(tab)
print(tab, f"\nChi-square = {chi2:.1f}, dof = {dof}, p = {p:.2g}; min expected count = {exp.min():.1f}")
tab.to_csv("data/processed/chi_square_table.csv")

# ---- figure ------------------------------------------------------------------------------
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.5, 0.9, 1]})
fig.patch.set_facecolor(BG); [style(a) for a in (a1, a2, a3)]
mods = list(models); w = 0.38
for i, (task, c) in enumerate([("A: office day today", BLUE), ("B: office day tomorrow", ORANGE)]):
    f1 = res[(res.task == task)].set_index("model").loc[mods, "F1"]
    a1.barh([k + (w/2 if i == 0 else -w/2) for k in range(len(mods))], f1, w, color=c, label=task)
a1.set_yticks(range(len(mods)), mods); a1.set_xlim(0, 1.05); a1.grid(axis="y", visible=False); a1.grid(axis="x", color="#e8e7e3")
a1.set_xlabel("F1 score (5-fold cross-validation)", color=MUTED); a1.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
a1.set_title("Four classifiers, two tasks", loc="left", color=INK, fontsize=11)
cm = cms[("B: office day tomorrow", bestB)]
a2.imshow(cm, cmap="Blues"); a2.grid(False)
for (r, c_), v_ in np.ndenumerate(cm): a2.text(c_, r, v_, ha="center", va="center", color=INK if v_ < cm.max()*0.6 else "white", fontsize=13)
a2.set_xticks([0, 1], ["pred: no", "pred: yes"]); a2.set_yticks([0, 1], ["true: no", "true: yes"])
a2.set_title(f"Task B confusion matrix\n({bestB})", loc="left", color=INK, fontsize=11)
pct = tab.div(tab.sum(axis=1), axis=0)["music 06-09"].reindex(["Office day", "School day", "Weekend"])
a3.bar(range(3), pct * 100, color=[ORANGE, BLUE, MUTED], width=0.6)
for k, v_ in enumerate(pct): a3.text(k, v_*100 + 2, f"{v_:.0%}", ha="center", color=INK, fontsize=10)
a3.set_xticks(range(3), pct.index); a3.set_ylim(0, 110); a3.set_ylabel("% of days", color=MUTED)
a3.set_title(f"Music between 06:00-09:00\nchi-square test, p = {p:.1g}", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("figures/09_classification_chi_square.png", dpi=160, facecolor=BG)
