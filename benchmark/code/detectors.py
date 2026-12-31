"""Two-sample drift detectors. Each maps (R, C, ctx) -> scalar statistic, larger = more evidence of drift.

R, C are (n, d) float arrays; categorical columns hold integer codes. ctx is built once per dataset
from the reference pool only: ctx.cat (bool mask), ctx.enc (row encoder), ctx.label_model, ctx.pca, ctx.iforest.
Thresholds are never taken from asymptotics: every detector is calibrated on the same no-drift draws (see run.py).
"""

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist


class Context:
    """Everything a detector may learn beforehand, fitted on reference rows that are never tested."""

    def __init__(self, X, cat, y=None, seed=0, max_levels=12):
        from sklearn.decomposition import PCA
        from sklearn.ensemble import IsolationForest, RandomForestClassifier

        self.memo = self.dmemo = (None, None, None)
        self.cat = np.asarray(cat, bool)
        self.num = ~self.cat
        self.med = np.nan_to_num(np.nanmedian(X, 0))
        Z = self.fill(X)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        self.levels = {j: np.unique(Z[:, j], return_counts=True) for j in np.nonzero(self.cat)[0]}
        self.levels = {j: v[np.argsort(-c)][:max_levels] for j, (v, c) in self.levels.items()}
        self.edges = {j: np.unique(np.quantile(Z[:, j], np.linspace(0, 1, 11)[1:-1])) for j in np.nonzero(self.num)[0]}
        E = self.enc(X)
        self.pca = PCA(n_components=min(E.shape[1], max(1, int(np.ceil(E.shape[1] / 2)))), random_state=seed).fit(E)
        self.iforest = IsolationForest(n_estimators=100, random_state=seed, n_jobs=1).fit(Z)
        self.label_model = None
        if y is not None:
            y = np.asarray(y)
            observed = np.isfinite(y) if np.issubdtype(y.dtype, np.number) else np.ones(len(y), bool)
            if np.unique(y[observed]).size > 1:
                self.label_model = RandomForestClassifier(100, min_samples_leaf=5, random_state=seed, n_jobs=1).fit(Z[observed], y[observed])

    def fill(self, X):
        return np.where(np.isnan(X), self.med, X)

    def enc(self, X):
        """Standardised numeric columns plus one-hot categorical columns (scaled so one mismatch costs 1)."""
        Z = self.fill(X)
        out = [np.clip((Z[:, self.num] - self.mu[self.num]) / self.sd[self.num], -10, 10)]
        out += [(Z[:, [j]] == v[None]) / np.sqrt(2) for j, v in self.levels.items()]
        return np.hstack(out).astype(np.float32)


# ---------- univariate ----------
def _pvals(R, C, ctx):
    if ctx.memo[0] is R and ctx.memo[1] is C:
        return ctx.memo[2]
    p = []
    for j in range(R.shape[1]):
        a, b = R[:, j], C[:, j]
        if ctx.cat[j]:
            u, k = np.unique(np.r_[a, b], return_inverse=True)
            if len(u) < 2:
                p.append(1.0)
                continue
            T = np.stack([np.bincount(k[: len(a)], minlength=len(u)), np.bincount(k[len(a) :], minlength=len(u))])
            o = np.argsort(-T.sum(0))
            T = np.c_[T[:, o[:11]], T[:, o[11:]].sum(1)] if len(u) > 12 else T
            T = T[:, T.sum(0) > 0]
            p.append(stats.chi2_contingency(T, correction=False)[1])
        else:
            p.append(stats.ks_2samp(a, b, method="asymp").pvalue)
    ctx.memo = (R, C, np.clip(np.array(p), 1e-300, 1))
    return ctx.memo[2]


def ks_min(R, C, ctx):
    return -np.log(_pvals(R, C, ctx).min())


def ks_fisher(R, C, ctx):
    return -np.log(_pvals(R, C, ctx)).sum()


def _hists(R, C, ctx):
    for j in range(R.shape[1]):
        if ctx.cat[j]:
            v = ctx.levels[j]
            f = lambda x: np.r_[(x[:, None] == v[None]).sum(0), (~np.isin(x, v)).sum()]
        else:
            e = ctx.edges[j]
            f = lambda x: np.bincount(np.searchsorted(e, x, side="right"), minlength=len(e) + 1)
        a, b = f(R[:, j]) + 0.5, f(C[:, j]) + 0.5
        yield a / a.sum(), b / b.sum()


def psi(R, C, ctx):
    return np.mean([((b - a) * np.log(b / a)).sum() for a, b in _hists(R, C, ctx)])


def js(R, C, ctx):
    k = lambda a, m: (a * np.log(a / m)).sum()
    return np.max([0.5 * k(a, (a + b) / 2) + 0.5 * k(b, (a + b) / 2) for a, b in _hists(R, C, ctx)])


def wasserstein(R, C, ctx):
    o = []
    for j in range(R.shape[1]):
        if ctx.cat[j]:
            v = ctx.levels[j]
            o.append(0.5 * np.abs((R[:, [j]] == v).mean(0) - (C[:, [j]] == v).mean(0)).sum())
        else:
            o.append(np.abs(np.sort(R[:, j]) - np.sort(C[:, j])).mean() / ctx.sd[j])
    return np.mean(o)


def mean_shift(R, C, ctx):
    A, B = ctx.enc(R), ctx.enc(C)
    return (((A.mean(0) - B.mean(0)) ** 2) / (A.var(0) + B.var(0) + 1e-3)).sum()


# ---------- multivariate ----------
def corr_shift(R, C, ctx):
    A, B = ctx.enc(R), ctx.enc(C)
    s = np.vstack([A, B]).std(0) + 1e-3
    return np.linalg.norm(np.cov((A / s).T) - np.cov((B / s).T))


def _dist(R, C, ctx):
    if ctx.dmemo[0] is R and ctx.dmemo[1] is C:
        return ctx.dmemo[2].copy(), len(R)
    Z = np.vstack([ctx.enc(R), ctx.enc(C)])
    ctx.dmemo = (R, C, cdist(Z, Z, "sqeuclidean"))
    return ctx.dmemo[2].copy(), len(R)


def mmd(R, C, ctx):
    D, n = _dist(R, C, ctx)
    h = np.median(D[:n, n:]) + 1e-9
    v = 0.0
    for s in (0.25, 1, 4):
        K = np.exp(-D / (h * s))
        np.fill_diagonal(K, 0)
        v += K[:n, :n].sum() / (n * (n - 1)) + K[n:, n:].sum() / (n * (n - 1)) - 2 * K[:n, n:].mean()
    return v


def energy(R, C, ctx):
    D, n = _dist(R, C, ctx)
    D = np.sqrt(np.maximum(D, 0))
    return 2 * D[:n, n:].mean() - D[:n, :n].mean() - D[n:, n:].mean()


def knn(R, C, ctx, k=5):
    D, n = _dist(R, C, ctx)
    np.fill_diagonal(D, np.inf)
    D += np.random.default_rng(0).random(D.shape) * 1e-9
    I = np.argpartition(D, k, 1)[:, :k] >= n
    g = np.arange(len(D)) >= n
    return (I == g[:, None]).mean()


def pca_rec(R, C, ctx):
    e = lambda X: (lambda E: ((E - ctx.pca.inverse_transform(ctx.pca.transform(E))) ** 2).sum(1))(ctx.enc(X))
    return stats.ks_2samp(e(R), e(C), method="asymp").statistic


def iforest(R, C, ctx):
    return stats.ks_2samp(ctx.iforest.score_samples(R), ctx.iforest.score_samples(C), method="asymp").statistic


def bbsd(R, C, ctx):
    A, B = ctx.label_model.predict_proba(R), ctx.label_model.predict_proba(C)
    return max(stats.ks_2samp(A[:, j], B[:, j], method="asymp").statistic for j in range(A.shape[1]))


# ---------- classifier two-sample tests (statistic = held-out AUC) ----------
def _auc(s, w):
    r = stats.rankdata(s)
    m = w.sum()
    return (r[w == 1].sum() - m * (m + 1) / 2) / (m * (len(w) - m))


def _cv(R, C, make, enc=None):
    from sklearn.model_selection import StratifiedKFold

    X = np.vstack([R, C]) if enc is None else np.vstack([enc(R), enc(C)])
    w = np.r_[np.zeros(len(R)), np.ones(len(C))].astype(int)
    a = []
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=0).split(X, w):
        a.append(_auc(make().fit(X[tr], w[tr]).predict_proba(X[te])[:, 1], w[te]))
    return np.mean(a)


def c2st_lr(R, C, ctx):
    from sklearn.linear_model import LogisticRegression

    return _cv(R, C, lambda: LogisticRegression(C=0.1, max_iter=200), ctx.enc)


def c2st_rf(R, C, ctx):
    from sklearn.ensemble import RandomForestClassifier

    X = np.vstack([R, C])
    w = np.r_[np.zeros(len(R)), np.ones(len(C))].astype(int)
    m = RandomForestClassifier(60, min_samples_leaf=2, oob_score=True, random_state=0, n_jobs=1).fit(X, w)
    return _auc(np.nan_to_num(m.oob_decision_function_[:, 1], nan=0.5), w)


def c2st_gbdt(R, C, ctx):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return _cv(
        R,
        C,
        lambda: HistGradientBoostingClassifier(
            max_iter=40,
            learning_rate=0.15,
            max_leaf_nodes=8,
            min_samples_leaf=max(3, min(20, len(R) // 10)),
            early_stopping=False,
            random_state=0,
        ),
    )


DETECTORS = dict(
    KS_min=ks_min,
    KS_Fisher=ks_fisher,
    PSI=psi,
    JS_max=js,
    Wasserstein=wasserstein,
    MeanShift=mean_shift,
    CorrShift=corr_shift,
    MMD=mmd,
    Energy=energy,
    kNN=knn,
    PCA_rec=pca_rec,
    IForest=iforest,
    BBSD=bbsd,
    C2ST_LR=c2st_lr,
    C2ST_RF=c2st_rf,
    C2ST_GBDT=c2st_gbdt,
)
