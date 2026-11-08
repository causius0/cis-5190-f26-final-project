"""Exploratory analysis: PCA + KMeans clustering of the Project B dataset.

Goal: see whether Fox vs NBC headlines separate in an unsupervised way,
and what the clusters actually correspond to (outlet? topic/section?).

Pipeline (each step prints debug info):
  1. Load the combined training CSV (scraped/url_train_combined.csv) through
     the SAME preprocessing used by the model (src/preprocess.py), so the
     text we cluster on is exactly what the classifier sees.
  2. TF-IDF vectorize the slug text (unigrams + bigrams, like the model).
  3. TruncatedSVD ("LSA") to a dense 100-dim space — PCA for sparse data.
  4. PCA down to 2D *of the SVD space* for plotting.
  5. KMeans with k=2 two ways:
       (a) on raw TF-IDF  -> interpretable centroids (top terms per cluster)
       (b) on SVD space   -> usually cleaner geometry, reported metrics
     and score each against the true outlet labels (ARI, NMI, best-map acc).
  6. Sweep k = 2..8 on the SVD space with inertia + silhouette to see if
     the data naturally prefers more than 2 clusters.
  7. Scatter plots (true labels vs clusters) saved to analysis/pca_kmeans.png.

Run from the repo root:  python3 analysis/pca_kmeans_explore.py
Outputs: printed report + analysis/pca_kmeans.png (nothing else is modified).
"""
from __future__ import annotations

import importlib.util
import os
import time
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless: write PNG, don't open a window
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

RANDOM_STATE = 42
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMBINED_CSV = os.path.join(REPO_ROOT, "scraped", "url_train_combined.csv")
OUT_PNG = os.path.join(REPO_ROOT, "analysis", "pca_kmeans.png")


def t(msg: str) -> None:
    """Timestamped debug print."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_data() -> tuple[list[str], list[str]]:
    """Load (texts, labels) via the exact preprocess.py used for submission."""
    spec = importlib.util.spec_from_file_location(
        "student_preproc", os.path.join(REPO_ROOT, "src", "preprocess.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    texts, labels = mod.prepare_data(COMBINED_CSV)
    t(f"loaded {len(texts)} rows from {COMBINED_CSV}")
    t(f"label counts: {dict(Counter(labels))}")
    t(f"sample texts: {texts[:3]}")
    return texts, labels


def best_map_accuracy(preds: np.ndarray, labels: list[str]) -> float:
    """KMeans cluster ids are arbitrary; accuracy is meaningful only after
    trying both ways of mapping {0,1} -> {FoxNews,NBC}. Take the better one."""
    acc_a = np.mean([("FoxNews" == l) == (0 == p) for p, l in zip(preds, labels)])
    acc_b = np.mean([("FoxNews" == l) == (1 == p) for p, l in zip(preds, labels)])
    return float(max(acc_a, acc_b))


def main() -> None:
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    texts, labels = load_data()

    # ---- 2. TF-IDF over slug text -------------------------------------------------
    t("vectorizing with TF-IDF (word 1-2 grams, min_df=3, sublinear)...")
    t0 = time.time()
    vec = TfidfVectorizer(
        ngram_range=(1, 2),      # unigrams + bigrams: style cues live in word pairs
        min_df=3,                # drop terms seen in <3 docs (noise, typos)
        max_df=0.5,              # drop terms in >50% of docs (stopword-ish)
        sublinear_tf=True,       # log-scaled term frequency, robust to repeats
    )
    X = vec.fit_transform(texts)
    t(f"tfidf matrix: {X.shape[0]} docs x {X.shape[1]} terms, "
      f"nnz={X.nnz} ({X.nnz / (X.shape[0] * X.shape[1]):.4%} dense), "
      f"took {time.time() - t0:.1f}s")

    # ---- 3. TruncatedSVD: PCA equivalent for sparse matrices ----------------------
    # sklearn's PCA needs dense input (32k x ~large terms would blow memory);
    # TruncatedSVD does the same kind of linear projection on sparse data.
    N_COMP = 100
    t(f"TruncatedSVD -> {N_COMP} dims...")
    t0 = time.time()
    svd = TruncatedSVD(n_components=N_COMP, random_state=RANDOM_STATE)
    X_svd = svd.fit_transform(X)  # dense [n_docs, 100]
    evr = svd.explained_variance_ratio_
    t(f"explained variance: first 5 comps={np.round(evr[:5], 4)}, "
      f"total captured={evr.sum():.3f} ({evr.sum():.1%} of variance), "
      f"took {time.time() - t0:.1f}s")

    # ---- 4. PCA to 2D for plotting (on the dense SVD space, not raw TF-IDF) -------
    t("PCA -> 2D for plotting...")
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    X_2d = pca2.fit_transform(X_svd)
    t(f"2D PCA captures {pca2.explained_variance_ratio_.sum():.3f} of the SVD space's variance")

    # ---- 5a. KMeans k=2 directly on TF-IDF: interpretable centroids ---------------
    t("KMeans k=2 on raw TF-IDF...")
    km_tfidf = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    cl_tfidf = km_tfidf.fit_predict(X)
    # Centroids live in term space, so we can rank terms by centroid weight:
    order = np.argsort(km_tfidf.cluster_centers_, axis=1)[:, ::-1]  # descending
    terms = np.array(vec.get_feature_names_out())
    for c in range(2):
        top = terms[order[c, :15]]
        n_fox = sum(1 for p, l in zip(cl_tfidf, labels) if p == c and l == "FoxNews")
        n_tot = int((cl_tfidf == c).sum())
        t(f"  cluster {c}: {n_tot} docs ({n_fox} FoxNews / {n_tot - n_fox} NBC)")
        t(f"    top terms: {', '.join(top)}")

    # ---- 5b. KMeans k=2 on SVD space: cleaner geometry ----------------------------
    t("KMeans k=2 on SVD space...")
    km_svd = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    cl_svd = km_svd.fit_predict(X_svd)
    ct = Counter(zip(cl_svd.tolist(), labels))
    t(f"  cluster x label crosstab (cluster_id, label) -> count: {dict(ct)}")
    for name, cl in (("tfidf-space", cl_tfidf), ("svd-space", cl_svd)):
        ari = adjusted_rand_score(labels, cl)
        nmi = normalized_mutual_info_score(labels, cl)
        acc = best_map_accuracy(cl, labels)
        t(f"  [{name}] vs true labels: ARI={ari:.4f} NMI={nmi:.4f} best-map-acc={acc:.4f}")

    # ---- 6. k sweep: does the data want more than 2 clusters? ---------------------
    t("sweeping k=2..8 on SVD space (inertia + silhouette)...")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=5, random_state=RANDOM_STATE).fit(X_svd)
        # silhouette on a 5k sample: exact score is O(n^2), too slow for 32k
        sil = silhouette_score(X_svd, km.labels_, sample_size=5000,
                               random_state=RANDOM_STATE)
        # cluster-size spread: tiny clusters usually mean the k is wrong
        sizes = np.bincount(km.labels_, minlength=k)
        t(f"  k={k}: inertia={km.inertia_:9.1f} silhouette={sil:.4f} "
          f"sizes={sorted(sizes.tolist(), reverse=True)}")

    # ---- 7. plots: same 2D scatter, colored by truth vs by cluster ----------------
    t("saving scatter plots...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for ax, colors, title in (
        (axes[0], {"FoxNews": "tab:red", "NBC": "tab:blue"}, "True outlet"),
        (axes[1], {0: "tab:green", 1: "tab:purple"}, "KMeans cluster (k=2, SVD space)"),
    ):
        if title.startswith("True"):
            for lab, col in colors.items():
                m = [i for i, l in enumerate(labels) if l == lab]
                ax.scatter(X_2d[m, 0], X_2d[m, 1], s=3, alpha=0.4, c=col, label=lab)
            ax.legend(markerscale=4)
        else:
            for cid, col in colors.items():
                m = cl_svd == cid
                ax.scatter(X_2d[m, 0], X_2d[m, 1], s=3, alpha=0.4, c=col, label=f"cluster {cid}")
            ax.legend(markerscale=4)
        ax.set_title(title)
    fig.suptitle("Project B headlines: PCA (2D of LSA space), 32k balanced docs")
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    t(f"wrote {OUT_PNG}")

    # ---- example URLs per SVD cluster, for eyeballing ------------------------------
    for c in range(2):
        idx = np.where(cl_svd == c)[0][:5]
        t(f"svd cluster {c} example urls: {[texts[i][:60] for i in idx]}")

    t("done")


if __name__ == "__main__":
    main()
