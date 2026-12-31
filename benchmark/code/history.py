"""Detectors made for monitoring: they know how much the table varies from block to block.

The 16 detectors in detectors.py compare two samples as if rows were independent. Consecutive records are not: ordinary weather, shifts and
campaigns make every block differ from random rows. The seven detectors in HISTORY measure that ordinary variation on past clean blocks
(ctx.past, rows that are never tested) and never look at the reference sample R.

    python periods.py run all --history
    python periods.py run all --detector history:C2ST_contiguous

T2_blocks        Hotelling's T2 of the block mean against past block means, shrunk covariance: the batch-means control chart
T2_summary       the same chart on simple block summaries (means, spreads, level shares), each entry first scaled by its own past variation
Z_blocks         mean squared z-score of the same summaries, correlations ignored
kNN_blocks       mean distance of the block summary to the five nearest past summaries, each entry scaled to its past range (after Redyuk et al., EDBT 2021)
MMD_blocks       mean kernel distance (MMD, random features) to the five nearest past blocks: the MMD of detectors.py with another reference
KS_blocks        mean over columns of the Kolmogorov-Smirnov distance (total variation for categories) to past rows, each scaled by its own past values
                 (the rule of CheXstray, Soin et al. 2022, and MMC+, Merkow et al. 2024)
W1_blocks        the same with the Wasserstein distance
*_shuffled       controls: the same detectors and past rows, but the rows are shuffled before they are cut into blocks
C2ST_contiguous  random-forest C2ST in which every test fold is a run of consecutive rows, so that neighbours cannot give a row away
"""

from functools import partial

import numpy as np
from scipy.stats import rankdata


def past_rows(ctx, shuffled=False):
    P = ctx.past
    return np.random.default_rng(0).permutation(P.reshape(-1, P.shape[2])).reshape(P.shape) if shuffled else P


def past_blocks(ctx, n, shuffled=False):
    """Disjoint blocks of n rows from every past chunk: array (blocks, n, columns) and the chunk of each block.
    shuffled: the same past rows in random order, so that blocks vary only as much as independent rows would."""
    P = past_rows(ctx, shuffled)
    k = P.shape[1] // n
    return P[:, : k * n].reshape(len(P) * k, n, -1), np.repeat(np.arange(len(P)), k)


def design_effects(ctx, n=100):
    """Ordinary variation per encoded column: variance of past block means times n, over the variance of single rows. 1 if rows were
    independent, n if a block repeats one value. Uses past clean rows only."""
    E = ctx.enc(ctx.past.reshape(-1, ctx.past.shape[2])).astype(float)
    k = len(E) // n
    v = E.var(0)
    return (n * E[: k * n].reshape(k, n, -1).mean(1).var(0, ddof=1))[v > 1e-4] / v[v > 1e-4]


def expected_gain(ctx, n=100):
    """Root mean square over mean of the design effects: how much a sum of squared column shifts gains, in standard deviations of its clean
    values, when every column is scaled by its block-to-block instead of its row-to-row variation. 1 if all columns vary alike."""
    d = design_effects(ctx, n)
    return float(np.sqrt((d**2).mean()) / d.mean())


def _cached(ctx, name, n, make):
    store = ctx.__dict__.setdefault("history", {})
    if (name, n) not in store:
        store[name, n] = make()
    return store[name, n]


def T2_blocks(R, C, ctx):
    from sklearn.covariance import ledoit_wolf

    def make():
        M = np.array([ctx.enc(b).mean(0) for b in past_blocks(ctx, len(C))[0]], float)
        S = ledoit_wolf(M)[0]
        return M.mean(0), np.linalg.pinv(S + 1e-6 * np.trace(S) / len(S) * np.eye(len(S)))

    m, W = _cached(ctx, "T2", len(C), make)
    d = ctx.enc(C).mean(0) - m
    return float(d @ W @ d)


def _summary(X, ctx):
    E = ctx.enc(X).astype(float)
    return np.r_[E.mean(0), np.log(E[:, : ctx.num.sum()].std(0) + 0.05)]


def T2_summary(R, C, ctx, shuffled=False):
    from sklearn.covariance import ledoit_wolf

    def make():
        M = np.array([_summary(b, ctx) for b in past_blocks(ctx, len(C), shuffled)[0]])
        centre = np.mean([_summary(b, ctx) for b in past_blocks(ctx, len(C))[0]], 0) if shuffled else M.mean(0)  # the control differs in spread only
        sd = M.std(0)
        sd = sd + 0.1 * np.median(sd) + 1e-6
        S = ledoit_wolf(M / sd)[0]
        return centre, sd, np.linalg.pinv(S + 1e-6 * np.eye(len(S)))

    m, sd, W = _cached(ctx, f"T2s{shuffled}", len(C), make)
    d = np.clip((_summary(C, ctx) - m) / sd, -20, 20)
    return float(d @ W @ d)


def Z_blocks(R, C, ctx):
    def make():
        M = np.array([_summary(b, ctx) for b in past_blocks(ctx, len(C))[0]])
        sd = M.std(0)
        return M.mean(0), sd + 0.1 * np.median(sd) + 1e-6

    m, s = _cached(ctx, "Z", len(C), make)
    return float((np.clip((_summary(C, ctx) - m) / s, -10, 10) ** 2).mean())


def kNN_blocks(R, C, ctx, k=5, shuffled=False):
    def make():
        M = np.array([_summary(b, ctx) for b in past_blocks(ctx, len(C), shuffled)[0]])
        lo, w = M.min(0), M.max(0) - M.min(0)
        w = w + 0.1 * np.median(w) + 1e-6
        return (M - lo) / w, lo, w

    M, lo, w = _cached(ctx, f"kNN{shuffled}", len(C), make)
    d = np.sqrt((((_summary(C, ctx) - lo) / w - M) ** 2).sum(1))
    return float(np.sort(d)[:k].mean())


def _distance(rows, x, ctx, j, wasserstein=False):
    """Distance of the values x to the sorted values `rows` of column j: total variation for categories, else Kolmogorov-Smirnov or Wasserstein."""
    if ctx.cat[j]:
        k = int(max(rows.max(), x.max())) + 1
        p, q = [np.bincount(v.astype(int), minlength=k) / len(v) for v in (rows, x)]
        return 0.5 * np.abs(p - q).sum()
    x = np.sort(x)
    i = np.arange(len(x))
    if wasserstein:
        return np.abs(x - np.quantile(rows, (i + 0.5) / len(x))).mean() / ctx.sd[j]
    F = np.searchsorted(rows, x, side="right") / len(rows), np.searchsorted(rows, x, side="left") / len(rows)
    return max(((i + 1) / len(x) - F[0]).max(), (F[1] - i / len(x)).max())


def KS_blocks(R, C, ctx, shuffled=False, wasserstein=False):
    d = C.shape[1]
    ordered = lambda P: np.sort(P.reshape(-1, d), axis=0)

    def make():
        """Distance of every past block to the rows of the other chunks: centre and spread per column."""

        def distances(shuffled):
            P = past_rows(ctx, shuffled)
            B, chunk = past_blocks(ctx, len(C), shuffled)
            D = np.empty((len(B), d))
            for c in np.unique(chunk):
                rest = ordered(np.delete(P, c, axis=0) if len(P) > 1 else P)
                for i in np.nonzero(chunk == c)[0]:
                    D[i] = [_distance(rest[:, j], B[i][:, j], ctx, j, wasserstein) for j in range(d)]
            return P, D

        P, D = distances(shuffled)
        centre = distances(False)[1].mean(0) if shuffled else D.mean(0)
        sd = D.std(0)
        return ordered(P), centre, sd + 0.1 * np.median(sd) + 1e-6

    rows, m, s = _cached(ctx, f"KS{shuffled}{wasserstein}", len(C), make)
    return float(np.mean([np.clip((_distance(rows[:, j], C[:, j], ctx, j, wasserstein) - m[j]) / s[j], -5, 10) for j in range(d)]))


def W1_blocks(R, C, ctx):
    return KS_blocks(R, C, ctx, wasserstein=True)


def C2ST_contiguous(R, C, ctx, folds=3):
    from sklearn.ensemble import RandomForestClassifier

    n = len(C)
    f = np.arange(n) * folds // n  # runs of consecutive rows for C; R is in random order, so its folds are random
    p = np.zeros((2, n))
    for k in range(folds):
        X, y = np.vstack([R[f != k], C[f != k]]), np.r_[np.zeros((f != k).sum()), np.ones((f != k).sum())]
        m = RandomForestClassifier(60, min_samples_leaf=2, random_state=0, n_jobs=1).fit(X, y)
        p[0, f == k], p[1, f == k] = m.predict_proba(R[f == k])[:, 1], m.predict_proba(C[f == k])[:, 1]
    return float((rankdata(np.r_[p[0], p[1]])[n:].sum() - n * (n + 1) / 2) / n**2)


def MMD_blocks(R, C, ctx, k=5, size=512, shuffled=False):
    def features():
        E = ctx.enc(ctx.past.reshape(-1, ctx.past.shape[2]))
        r = np.random.default_rng(0)
        a, b = E[r.integers(0, len(E), 2000)], E[r.integers(0, len(E), 2000)]
        d = np.sqrt(((a - b) ** 2).sum(1))
        width = np.median(d[d > 0]) if (d > 0).any() else 1.0  # median distance, as in the two-sample MMD
        return r.normal(size=(E.shape[1], size)) / width, r.uniform(0, 2 * np.pi, size)

    W, u = _cached(ctx, "MMD features", 0, features)
    embed = lambda X: np.cos(ctx.enc(X) @ W + u).mean(0) * np.sqrt(2 / size)
    M = _cached(ctx, f"MMD{shuffled}", len(C), lambda: np.array([embed(b) for b in past_blocks(ctx, len(C), shuffled)[0]]))
    return float(np.sort(((M - embed(C)) ** 2).sum(1))[:k].mean())


HISTORY = dict(T2_blocks=T2_blocks, T2_summary=T2_summary, Z_blocks=Z_blocks, kNN_blocks=kNN_blocks, KS_blocks=KS_blocks, MMD_blocks=MMD_blocks, W1_blocks=W1_blocks)
CONTROLS = dict(  # same past rows, order destroyed: is it the blocks or just more reference data?
    T2_shuffled=partial(T2_summary, shuffled=True),
    kNN_shuffled=partial(kNN_blocks, shuffled=True),
    KS_shuffled=partial(KS_blocks, shuffled=True),
    MMD_shuffled=partial(MMD_blocks, shuffled=True),
    W1_shuffled=partial(KS_blocks, shuffled=True, wasserstein=True),
)
