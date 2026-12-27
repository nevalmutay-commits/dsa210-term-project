"""Unsupervised learning I + II: compare k-means, hierarchical (Ward) and DBSCAN on my daily
profiles, choose k with the elbow + silhouette methods, and compare PCA with t-SNE."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from common import load, hourly_grid, label_days, JOB_START, END
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG

steps, s, work, travel = load()
days = [d for d in pd.date_range(JOB_START, END) if d not in travel and steps[steps.date == d].steps.sum() > 300]
st, mu = hourly_grid(steps, s, days)
blocks = lambda m, n: pd.DataFrame({f"{n}_{h:02d}-{h+4:02d}": m.loc[:, h:h+3].sum(axis=1) for h in range(0, 24, 4)})
Xs = StandardScaler().fit_transform(np.log1p(pd.concat([blocks(st, "steps"), blocks(mu, "music")], axis=1)))
lab = label_days(days, work.date); office = (lab == "Office day").values

ks = range(1, 9)
inertia = [KMeans(k, n_init=20, random_state=0).fit(Xs).inertia_ for k in ks]
sil = {k: silhouette_score(Xs, KMeans(k, n_init=20, random_state=0).fit_predict(Xs)) for k in range(2, 9)}

# DBSCAN: eps from the "knee" of the 4-nearest-neighbour distance curve
kd = np.sort(NearestNeighbors(n_neighbors=4).fit(Xs).kneighbors(Xs)[0][:, -1])
eps = float(np.percentile(kd, 85))
algos = {"K-means (k=2)": KMeans(2, n_init=20, random_state=0).fit_predict(Xs),
         "Hierarchical, Ward (k=2)": AgglomerativeClustering(2, linkage="ward").fit_predict(Xs),
         f"DBSCAN (eps={eps:.1f}, min_samples=4)": DBSCAN(eps=eps, min_samples=4).fit_predict(Xs)}
rows = []
for name, c in algos.items():
    n_cl = len(set(c) - {-1})
    best = max(set(c) - {-1}, key=lambda g: (office & (c == g)).sum()) if n_cl else None
    rows.append({"method": name, "clusters": n_cl, "noise points": int((c == -1).sum()),
                 "ARI vs office/other": round(adjusted_rand_score(office, c), 2),
                 "office days in best cluster": f"{(office & (c == best)).sum()}/{office.sum()}" if n_cl else "-",
                 "purity of that cluster": f"{(office & (c == best)).sum() / (c == best).sum():.0%}" if n_cl else "-"})
res = pd.DataFrame(rows); print(res.to_string(index=False)); res.to_csv("data/processed/clustering_comparison.csv", index=False)

pca = PCA().fit(Xs); ev = np.cumsum(pca.explained_variance_ratio_)
print("PCA cumulative explained variance (PC1..PC4):", np.round(ev[:4], 2))
p2 = pca.transform(Xs)[:, :2]
ts = TSNE(2, perplexity=15, random_state=0, init="pca").fit_transform(Xs)

fig, ax = plt.subplots(1, 5, figsize=(19, 4.2), gridspec_kw={"width_ratios": [1, 1, 1, 1.2, 1.2]})
fig.patch.set_facecolor(BG); [style(a) for a in ax]
ax[0].plot(list(ks), inertia, color=BLUE, marker="o"); ax[0].set_xlabel("k", color=MUTED)
ax[0].set_title("Elbow method\n(k-means inertia)", loc="left", color=INK, fontsize=11)
ax[0].set_xticks(list(ks))
axs = ax[1]; axs.plot(list(sil), list(sil.values()), color=BLUE, marker="o"); axs.set_xlabel("k", color=MUTED)
axs.set_title("Silhouette score\n(higher = better separated)", loc="left", color=INK, fontsize=11)
ax = [ax[0], ax[2], ax[3], ax[4]]   # remaining panels: PCA variance, PCA map, t-SNE map
ax[1].bar(range(1, len(ev) + 1), pca.explained_variance_ratio_, color=BLUE)
ax[1].plot(range(1, len(ev) + 1), ev, color=ORANGE, marker="o", ms=4)
ax[1].set_xlabel("principal component", color=MUTED)
ax[1].set_title(f"PCA explained variance\n(PC1+PC2 = {ev[1]:.0%})", loc="left", color=INK, fontsize=11)
for a, emb, t in [(ax[2], p2, "PCA map"), (ax[3], ts, "t-SNE map")]:
    a.grid(False)
    a.scatter(emb[~office, 0], emb[~office, 1], s=22, facecolors="none", edgecolors=MUTED, label="other days")
    a.scatter(emb[office, 0], emb[office, 1], s=26, color=ORANGE, label="office days")
    a.set_xticks([]); a.set_yticks([]); a.set_title(f"{t} of daily profiles", loc="left", color=INK, fontsize=11)
ax[3].legend(frameon=False, fontsize=9, labelcolor=INK, loc="best")
fig.tight_layout(); fig.savefig("figures/10_clustering_methods_tsne.png", dpi=160, facecolor=BG)
