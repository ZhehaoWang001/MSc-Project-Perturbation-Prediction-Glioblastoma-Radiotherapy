"""Scoring functions from the original v13 common-metric benchmark."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import entropy, pearsonr, spearmanr, ttest_ind, wasserstein_distance
from sklearn.metrics import auc, precision_recall_curve

SEED = 42


def corr(x, y):
    return float(pearsonr(x, y)[0]) if np.std(x) > 1e-12 and np.std(y) > 1e-12 else np.nan


def kernel_distances(p, q, bw):
    """Same kernel as export; SciPy float64 avoids torch float32 roundoff."""
    ds = [cdist(p, p, "sqeuclidean") / p.shape[1],
          cdist(q, q, "sqeuclidean") / q.shape[1],
          cdist(p, q, "sqeuclidean") / p.shape[1]]
    kernels = [sum(np.exp(-d / (2 * bw * scale ** 2))
                   for scale in (0.5, 1., 2., 4.)) / 4 for d in ds]
    xx, yy, xy = kernels
    biased = float(xx.mean() + yy.mean() - 2 * xy.mean())
    unbiased = float((xx.sum() - np.trace(xx)) / (len(p) * (len(p) - 1))
                     + (yy.sum() - np.trace(yy)) / (len(q) * (len(q) - 1))
                     - 2 * xy.mean())
    return max(biased, 0), unbiased


def local_energy(p, q):
    rng = np.random.default_rng(SEED)
    if len(p) > 400:
        p = p[rng.choice(len(p), 400, replace=False)]
    if len(q) > 400:
        q = q[rng.choice(len(q), 400, replace=False)]
    k = min(30, len(p) - 1, len(q) - 1)
    pp, qq, pq = cdist(p, p), cdist(q, q), cdist(p, q)
    near = lambda d: np.partition(d, k - 1, axis=1)[:, :k].mean(axis=1)
    return float(((near(pq) - near(pp)).sum() +
                  (near(pq.T) - near(qq)).sum()) / (len(p) + len(q)))


def metrics(p, q, ctrl_mean, ctrl_test, bw):
    p, q = np.asarray(p, float), np.asarray(q, float)
    pm, qm = p.mean(0), q.mean(0)
    dp, dq = pm - ctrl_mean, qm - ctrl_mean
    vp, vq = p.var(0, ddof=1), q.var(0, ddof=1)
    elig = vq > 1e-8
    pp, qq, pq = cdist(p, p), cdist(q, q), cdist(p, q)
    mmd, ummd = kernel_distances(p, q, bw)
    water = np.array([wasserstein_distance(a, b) for a, b in zip(p.T, q.T)])
    # Export uses cell-level uncorrected Welch labels. This is descriptive,
    # not sample-level biological significance.
    pv = ttest_ind(q, ctrl_test, axis=0, equal_var=False, nan_policy="omit").pvalue
    pv[~np.isfinite(pv)] = 1.
    labels = pv < .05
    precision, recall, _ = precision_recall_curve(labels, np.abs(dp))
    auprc = auc(recall, precision)
    kl = []
    for a, b in zip(p.T, q.T):
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        if hi - lo < 1e-6:
            kl.append(0.)
        else:
            edges = np.linspace(lo, hi, 51)
            ah = np.histogram(a, edges, density=True)[0] + 1e-10
            bh = np.histogram(b, edges, density=True)[0] + 1e-10
            kl.append(entropy(ah / ah.sum(), bh / bh.sum()))
    r = {
        "MSE": np.mean((pm-qm)**2), "PCC-delta": corr(dp, dq),
        "Pearson-mean": corr(pm, qm),
        "E-distance": 2*pq.mean()-pp.mean()-qq.mean(),
        "Wasserstein": water.mean(), "KL-divergence": np.mean(kl),
        "Local-E-distance": local_energy(p, q),
        "MMD2": mmd, "MMD2-unbiased-sensitivity": ummd,
        "Variance-retained-percent": 100*vp.sum()/vq.sum(),
        "Median-gene-variance-ratio": np.median(vp[elig]/vq[elig]),
        "Predicted-total-variance": vp.sum(), "Observed-total-variance": vq.sum(),
        "Common-DEGs": len(set(np.argsort(np.abs(dp))[-100:]) &
                           set(np.argsort(np.abs(dq))[-100:])) / 100,
        "AUPRC": auprc, "AUPRC-positive-genes": int(labels.sum()),
        "AUPRC-prevalence": labels.mean(),
        "AUPRC-excess-over-prevalence": auprc-labels.mean(),
        "n_cells": len(p), "n_features": p.shape[1],
        "delta_direction_agreement": np.mean(np.sign(dp) == np.sign(dq)),
        "variance_pearson": corr(vp, vq),
        "variance_spearman": float(spearmanr(vp, vq)[0]),
        "genes_variance_ratio_0.5_to_2_fraction": np.mean((vp[elig]/vq[elig] >= .5) &
                                                       (vp[elig]/vq[elig] <= 2)),
        "negative_value_fraction": float(np.mean(p < 0)),
    }
    return r, (pm, qm, dp, dq, vp, vq, water)
