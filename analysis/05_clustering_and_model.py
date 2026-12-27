"""Can an algorithm discover my office days from steps + music alone, without the turnstile data?
(1) Unsupervised: k-means clustering of daily profiles.
(2) Supervised: logistic regression predicting 'office day', evaluated with cross-validation."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from common import load, hourly_grid, label_days, JOB_START, END
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG

steps, s, work, travel = load()
days = [d for d in pd.date_range(JOB_START, END) if d not in travel and steps[steps.date == d].steps.sum() > 300]
st, mu = hourly_grid(steps, s, days)
lab = label_days(days, work.date)

# features: steps and music minutes in six 4-hour blocks (00-04, 04-08, ... 20-24), log-scaled
blocks = lambda m, name: pd.DataFrame({f"{name}_{h:02d}-{h+4:02d}": m.loc[:, h:h+3].sum(axis=1) for h in range(0, 24, 4)})
X = np.log1p(pd.concat([blocks(st, "steps"), blocks(mu, "music")], axis=1))
Xs = StandardScaler().fit_transform(X)

# ---- (1) k-means: choose k by silhouette score
sil = {k: silhouette_score(Xs, KMeans(k, n_init=20, random_state=0).fit_predict(Xs)) for k in range(2, 7)}
k = max(sil, key=sil.get)
km = KMeans(k, n_init=20, random_state=0).fit(Xs)
cl = pd.Series(km.labels_, index=days)
print("Silhouette by k:", {kk: round(v, 3) for kk, v in sil.items()}, "-> k =", k)
ct = pd.crosstab(cl.rename("cluster"), lab.rename("true day type"))
print(ct)
office_cluster = ct["Office day"].idxmax()
found = (cl == office_cluster)
is_office = lab == "Office day"
print(f"Cluster {office_cluster} captures {found[is_office].mean():.0%} of office days; "
      f"{is_office[found].mean():.0%} of that cluster are office days. ARI(office vs rest) = "
      f"{adjusted_rand_score(is_office, found):.2f}")

# ---- (2) logistic regression with 5-fold cross-validation
y = is_office.astype(int).values
cv = StratifiedKFold(5, shuffle=True, random_state=0)
model = LogisticRegression(max_iter=1000, C=0.5)
pred = cross_val_predict(model, Xs, y, cv=cv)
print(classification_report(y, pred, target_names=["other day", "office day"], digits=2))
print("Confusion matrix:\n", confusion_matrix(y, pred))
coef = pd.Series(model.fit(Xs, y).coef_[0], index=X.columns).sort_values()
print("Most informative features:\n", coef.round(2).tail(4).to_string(), "\n", coef.round(2).head(3).to_string())

# ---- figure: PCA map of days, colour = cluster found, marker = true type
pc = PCA(2, random_state=0).fit_transform(Xs)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.3, 1]})
fig.patch.set_facecolor(BG); style(a1); style(a2); a1.grid(False)
markers = {"Office day": "o", "Evening before office": "^", "School weekday": "s", "Weekend": "D"}
for t, m in markers.items():
    sel = (lab == t).values
    a1.scatter(pc[sel, 0], pc[sel, 1], marker=m, s=46, linewidths=1.6,
               facecolors=[ORANGE if c == office_cluster else "none" for c in cl[sel]],
               edgecolors=[ORANGE if c == office_cluster else MUTED for c in cl[sel]], label=t)
a1.set_title("Each day as a point (PCA of daily profiles)\nfilled orange = the cluster k-means found", loc="left", color=INK, fontsize=11)
a1.set_xlabel("PC 1", color=MUTED); a1.set_ylabel("PC 2", color=MUTED)
leg = a1.legend(frameon=False, fontsize=9, labelcolor=INK, title="true day type (marker)", title_fontsize=9)
for h in leg.legend_handles: h.set_facecolor("none"); h.set_edgecolor(MUTED)

top = pd.concat([coef.tail(4), coef.head(2)]).sort_values()
a2.barh(range(len(top)), top.values, color=[ORANGE if v > 0 else BLUE for v in top.values], height=0.6)
a2.set_yticks(range(len(top)), [c.replace("_", " ") for c in top.index], fontsize=9)
a2.axvline(0, color=MUTED, lw=0.8); a2.grid(axis="y", visible=False); a2.grid(axis="x", color="#e8e7e3")
a2.set_title("What the model uses to spot an office day\n(logistic regression weights)", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("figures/05_clustering_and_model.png", dpi=160, facecolor=BG)
