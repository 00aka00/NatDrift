"""Repairs: steps that keep ordinary block-to-block variation away from an unchanged two-sample detector.

Records arrive in an order. Some columns (hour of day, weather, batch) take similar values in neighbouring records, so a block of consecutive
rows differs from a random sample even when nothing has changed. A repair uses past clean rows (ctx.past, rows that are never tested) and sees
neither the window nor the drift when it is set up. It wraps all detectors alike: the windows, the injected drift and the seeds stay the same.

    python periods.py run all --repair rule            -> results_periods_rule/
    python periods.py run all --repair rule --history  the block-history detectors on the kept columns

rule     drop columns by their design effect. D is the variance of the means of past blocks of 100 rows, times 100, over the variance of single
         rows (1 for independent rows, 100 if a block repeats one value). The columns with the k smallest D are kept, k = argmax sum(D)/sqrt(sum(D^2)).
         Nothing is tuned. A detector that adds up column shifts gains from every column dropped here if drift is in proportion to ordinary
         block variation, and all the more if it is less than that (theory.tex).
divide   keep all columns, but divide every column's share of the statistic by D: the first-order correction of Rao and Scott (1984) for one
         chi-square test, applied to every column before the columns are put together. Needs a detector that adds up or compares columns or
         distances; the two forests, boosting and the label model have no such version.
half     as `divide`, by the square root of D
twice    as `divide`, by the square of D
shuffled control for `divide`: D is estimated after the past rows were shuffled, as it would be from random windows (D is then about 1)
names    drop the columns that a person recognises as clock or calendar (clock_columns.json, written down before any score was computed)
matched  keep all columns; the reference sample is drawn from past rows with the same clock and calendar values as the window
large    keep all columns; the reference sample is 1,500 past rows instead of as many rows as the window has
block    keep all columns; the reference sample is a past block of consecutive rows instead of random rows
time     drop columns associated with the order of the rows: maximal information coefficient above 60 shuffles (after Pinto et al., KDD-ADF 2019)
lowpc    replace the columns by the principal components with the smallest variance, the last 10% in total (Kuncheva and Faithfull, TNNLS 2014)
stable   replace the columns by the linear combinations that vary least from block to block relative to rows, cut by the same criterion as `rule`
         (a linear form of stationary subspace analysis, Blythe et al., TNNLS 2012, learned from clean data)
random   control for `rule`: drop as many columns, chosen at random
"""

import json
import os
import zlib

import numpy as np
from detectors import DETECTORS, Context, _auc, _hists, _pvals, c2st_lr, energy, knn, mmd, pca_rec
from scipy.spatial.distance import cdist

CLOCK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clock_columns.json")
BLOCK = 100


# ---------------------------------------------------------------- what is learned from past clean rows
def column_effects(past, cat, n=BLOCK):
    """Design effect of the block mean of every column. past: chunks x rows x columns, in time order within a chunk. NaN if constant.
    Numeric columns are clipped at their .5% and 99.5% quantiles; a categorical column is the vector of its level indicators."""
    X = past.reshape(-1, past.shape[2]).astype(float)
    D = np.full(X.shape[1], np.nan)
    for j in range(X.shape[1]):
        x = X[:, j]
        if cat[j]:
            E = (x[:, None] == np.unique(x)[None]).astype(float)
        else:
            E = np.clip(x, *np.quantile(x, [0.005, 0.995]))[:, None]
        v = E.var(0).sum()
        if v > 0:
            D[j] = n * E[: len(E) // n * n].reshape(-1, n, E.shape[1]).mean(1).var(0, ddof=1).sum() / v
    return D


def screen(D):
    """Columns to keep and the predicted gain: sum(D)/sqrt(sum(D^2)) over the kept columns, relative to all columns."""
    known = np.isfinite(D)
    order = np.argsort(np.where(known, D, np.inf), kind="stable")[: known.sum()]
    keep = ~known  # constant in the past: no evidence against the column
    if not len(order):
        return keep, 1.0
    S, Q = np.cumsum(D[order]), np.cumsum(D[order] ** 2)
    value = np.where(Q > 0, S / np.sqrt(np.where(Q > 0, Q, 1)), 0)  # D = 0: every block has the same composition
    k = int(np.argmax(value)) + 1
    keep[order[:k]] = True
    return keep, float(value[k - 1] / value[-1])


def time_association(x, cat, shuffles=60, size=1500):
    """Does the column depend on the order of the rows? Maximal information coefficient on equal-frequency grids, against shuffled orders."""
    x = x[np.linspace(0, len(x) - 1, min(size, len(x))).astype(int)]
    n = len(x)
    grids = []
    for a in (2, 3, 4, 6, 8, 12):
        if cat:
            u, c = np.unique(x, return_counts=True)
            top = u[np.argsort(-c, kind="stable")][: a - 1]
            g = np.where(np.isin(x, top), np.searchsorted(np.sort(top), x), a - 1)
        else:
            g = np.searchsorted(np.unique(np.quantile(x, np.linspace(0, 1, a + 1)[1:-1])), x, side="right")
        g = np.unique(g, return_inverse=True)[1]
        for b in (2, 3, 4, 6, 8, 12, 16, 24, 32, 40):
            if g.max() > 0 and a * b <= n**0.6:
                grids.append((g, np.arange(n) * b // n, g.max() + 1, b))

    def mic(order):
        best = 0.0
        for g, t, a, b in grids:
            p = np.bincount(g[order] * b + t, minlength=a * b).reshape(a, b) / n
            q = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
            m = p > 0
            best = max(best, (p[m] * np.log(p[m] / q[m])).sum() / np.log(min(a, b)))
        return best

    r = np.random.default_rng(0)
    return bool(grids) and mic(np.arange(n)) > max(mic(r.permutation(n)) for _ in range(shuffles))


def clock_columns(key, cols):
    names = json.load(open(CLOCK_FILE, encoding="utf-8")).get(key, [])
    missing = set(names) - {c.strip() for c in cols}
    return np.array([c.strip() in names for c in cols]), sorted(missing)


# ---------------------------------------------------------------- views of the data
class Columns:
    """The detectors see only some columns; whatever they learn beforehand is learned from these columns."""

    def __init__(self, ctx, keep):
        self.keep = keep
        self.ctx = Context(ctx.pool[:, keep], ctx.cat[keep], ctx.pool_y)
        self.ctx.past = ctx.past[:, :, keep]
        self.last = (None, None, None)

    def rows(self, R, C):
        if self.last[0] is not R or self.last[1] is not C:  # detectors share distances and p-values if they get the same arrays
            self.last = (R, C, (R[:, self.keep], C[:, self.keep]))
        return self.last[2]


class LowVariance:
    def __init__(self, ctx, share=0.9):
        E = ctx.enc(ctx.pool).astype(float)
        self.base, self.mean = ctx, E.mean(0)
        _, s, V = np.linalg.svd(E - self.mean, full_matrices=False)
        first = np.searchsorted(np.cumsum(s**2) / (s**2).sum(), share) + 1  # components that carry the first 90%
        ok = np.arange(len(s))[s > 1e-6 * s[0]]
        self.V = V[ok[min(first, len(ok) - 1) :]].T
        self.ctx = Context(self.project(ctx.pool), np.zeros(self.V.shape[1], bool), ctx.pool_y)
        self.last = (None, None, None)

    def project(self, X):
        return (self.base.enc(X) - self.mean) @ self.V

    def rows(self, R, C):
        if self.last[0] is not R or self.last[1] is not C:
            self.last = (R, C, (self.project(R), self.project(C)))
        return self.last[2]


class Stable(LowVariance):
    """Directions v with a small ratio of block to row variance, scaled to unit row variance."""

    def __init__(self, ctx):
        from scipy.linalg import eigh
        from sklearn.covariance import ledoit_wolf

        P = ctx.past
        E = ctx.enc(P.reshape(-1, P.shape[2])).astype(float)
        E = E[:, E.var(0) > 1e-6]
        self.used = ctx.enc(P.reshape(-1, P.shape[2])).var(0) > 1e-6
        self.base, self.mean = ctx, E.mean(0)
        k = len(E) // BLOCK
        between = BLOCK * ledoit_wolf(E[: k * BLOCK].reshape(k, BLOCK, -1).mean(1))[0]
        within = ledoit_wolf(E)[0]
        effects, V = eigh(between, within + 1e-6 * np.eye(len(within)))
        self.V = V[:, screen(np.maximum(effects, 0))[0]]
        self.ctx = Context(self.project(ctx.pool), np.zeros(self.V.shape[1], bool), ctx.pool_y)
        self.last = (None, None, None)

    def project(self, X):
        return (self.base.enc(X)[:, self.used] - self.mean) @ self.V


class Reference:
    """The same columns, but another reference sample. It depends on the window alone, so all detectors get the same one."""

    def __init__(self, ctx, clock=None):
        self.ctx, self.clock, self.last = ctx, clock, (None, None, None)
        self.flat = ctx.past.reshape(-1, ctx.past.shape[2])
        if clock is not None:
            self.first = int(np.nonzero(clock)[0][0])
            self.cells = [self.index(self.flat[:, clock]), self.index(self.flat[:, [self.first]])]

    @staticmethod
    def index(Z):
        out = {}
        for i, z in enumerate(map(tuple, Z)):
            out.setdefault(z, []).append(i)
        return {k: np.array(v) for k, v in out.items()}

    def rows(self, R, C):
        if self.last[0] is R and self.last[1] is C:
            return self.last[2]
        r = np.random.default_rng(zlib.crc32(np.ascontiguousarray(C).tobytes()))
        n = len(C)
        if self.clock is None:
            P = self.ctx.past
            k = r.integers(P.shape[1] // n)
            new = P[r.integers(len(P)), k * n : (k + 1) * n]
        else:  # same clock and calendar values; if the combination never occurred, the same value of the first such column; else any row
            pick = []
            for z, h in zip(map(tuple, C[:, self.clock]), C[:, self.first]):
                rows = self.cells[0].get(z)
                rows = self.cells[1].get((h,)) if rows is None else rows
                pick.append(r.integers(len(self.flat)) if rows is None else r.choice(rows))
            new = self.flat[pick]
        self.last = (R, C, (new, C))
        return self.last[2]


class Weighted(Context):
    """Encoded columns divided by the square root of the design effect of their column."""

    def __init__(self, X, cat, weight):
        self.weight, self.scale = np.sqrt(weight), None
        super().__init__(X, cat)

    def enc(self, X):
        E = super().enc(X)
        if self.scale is None:
            w = np.r_[self.weight[self.num], *[np.full(len(v), self.weight[j]) for j, v in self.levels.items()]]
            self.scale = (w / np.sqrt((w**2).mean())).astype(np.float32)
        return E * self.scale


class Divide:
    def __init__(self, ctx, power=1.0, shuffled=False):
        past = ctx.past
        if shuffled:
            past = np.random.default_rng(0).permutation(past.reshape(-1, past.shape[2])).reshape(past.shape)
        D = column_effects(past, ctx.cat)
        D = np.where(np.isfinite(D), D, np.nanmedian(D))
        self.D = np.maximum(D, 0.1 * np.median(D)) ** power
        self.ctx = Weighted(ctx.pool, ctx.cat, 1 / self.D)
        self.plain = ctx

    def rows(self, R, C):
        return R, C


def _divided(view):
    D, plain = view.D, view.plain
    log_p = lambda R, C, ctx: -np.log(_pvals(R, C, plain)) / D

    def corr_shift(R, C, ctx):
        A, B = plain.enc(R), plain.enc(C)
        s = (np.vstack([A, B]).std(0) + 1e-3) / ctx.scale
        return np.linalg.norm(np.cov((A / s).T) - np.cov((B / s).T))

    def mean_shift(R, C, ctx):
        A, B = plain.enc(R), plain.enc(C)
        return (ctx.scale**2 * (A.mean(0) - B.mean(0)) ** 2 / (A.var(0) + B.var(0) + 1e-3)).sum()

    def wasserstein(R, C, ctx):
        o = []
        for j in range(R.shape[1]):
            if ctx.cat[j]:
                v = ctx.levels[j]
                d = 0.5 * np.abs((R[:, [j]] == v).mean(0) - (C[:, [j]] == v).mean(0)).sum()
            else:
                d = np.abs(np.sort(R[:, j]) - np.sort(C[:, j])).mean() / ctx.sd[j]
            o.append(d / np.sqrt(D[j]))
        return np.mean(o)

    kl = lambda a, m: (a * np.log(a / m)).sum()
    return dict(
        KS_min=lambda R, C, ctx: log_p(R, C, ctx).max(),
        KS_Fisher=lambda R, C, ctx: log_p(R, C, ctx).sum(),
        PSI=lambda R, C, ctx: np.mean([((b - a) * np.log(b / a)).sum() / d for (a, b), d in zip(_hists(R, C, plain), D)]),
        JS_max=lambda R, C, ctx: np.max([(0.5 * kl(a, (a + b) / 2) + 0.5 * kl(b, (a + b) / 2)) / d for (a, b), d in zip(_hists(R, C, plain), D)]),
        Wasserstein=wasserstein,
        MeanShift=mean_shift,
        CorrShift=corr_shift,
        MMD=mmd,
        Energy=energy,
        kNN=knn,
        PCA_rec=pca_rec,
        C2ST_LR=c2st_lr,
    )


class Large:
    """One fixed reference sample, the rows on which the context was fitted."""

    def __init__(self, ctx):
        self.ctx, self.R = ctx, ctx.pool.copy()

    def rows(self, R, C):
        return self.R, C


def _unequal():
    """Versions of the detectors for a reference that is larger than the window; the others work as they are. Classes are weighted equally."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    def dist(R, C, ctx):
        if ctx.__dict__.get("large", (None,))[0] is not R:
            E = ctx.enc(R)
            ctx.large, ctx.window = (R, E, cdist(E, E, "sqeuclidean")), (None,)
        if ctx.window[0] is not C:
            F = ctx.enc(C)
            ctx.window = C, cdist(ctx.large[1], F, "sqeuclidean"), cdist(F, F, "sqeuclidean")
        return ctx.large[2], *ctx.window[1:]

    def mmd(R, C, ctx):
        a, b, c = dist(R, C, ctx)
        h, (m, n), v = np.median(b) + 1e-9, b.shape, 0.0
        for s in (0.25, 1, 4):
            K = lambda D: np.exp(-D / (h * s))
            v += (K(a).sum() - m) / (m * (m - 1)) + (K(c).sum() - n) / (n * (n - 1)) - 2 * K(b).mean()
        return v

    def energy(R, C, ctx):
        a, b, c = dist(R, C, ctx)
        f = lambda D: np.sqrt(np.maximum(D, 0)).mean()
        return 2 * f(b) - f(a) - f(c)

    def knn(R, C, ctx, k=5):  # share of window rows among the nearest neighbours of the window rows
        _, b, c = dist(R, C, ctx)
        c = c.copy()
        np.fill_diagonal(c, np.inf)
        D = np.hstack([b.T, c])
        D = D + np.random.default_rng(0).random(D.shape) * 1e-9
        return (np.argpartition(D, k, 1)[:, :k] >= len(R)).mean()

    def wasserstein(R, C, ctx):
        o, q = [], (np.arange(len(C)) + 0.5) / len(C)
        for j in range(R.shape[1]):
            if ctx.cat[j]:
                v = ctx.levels[j]
                o.append(0.5 * np.abs((R[:, [j]] == v).mean(0) - (C[:, [j]] == v).mean(0)).sum())
            else:
                o.append(np.abs(np.quantile(R[:, j], q) - np.sort(C[:, j])).mean() / ctx.sd[j])
        return np.mean(o)

    def cross_validated(R, C, make, enc=None):
        X = np.vstack([R, C]) if enc is None else np.vstack([enc(R), enc(C)])
        w = np.r_[np.zeros(len(R)), np.ones(len(C))].astype(int)
        folds = StratifiedKFold(3, shuffle=True, random_state=0).split(X, w)
        return np.mean([_auc(make().fit(X[a], w[a]).predict_proba(X[b])[:, 1], w[b]) for a, b in folds])

    def forest(R, C, ctx):
        X, w = np.vstack([R, C]), np.r_[np.zeros(len(R)), np.ones(len(C))].astype(int)
        m = RandomForestClassifier(60, min_samples_leaf=2, oob_score=True, random_state=0, n_jobs=1, class_weight="balanced_subsample").fit(X, w)
        return _auc(np.nan_to_num(m.oob_decision_function_[:, 1], nan=0.5), w)

    boosting = lambda n: HistGradientBoostingClassifier(
        max_iter=40, learning_rate=0.15, max_leaf_nodes=8, min_samples_leaf=max(3, min(20, n // 10)), early_stopping=False, random_state=0, class_weight="balanced"
    )
    return dict(
        MMD=mmd,
        Energy=energy,
        kNN=knn,
        Wasserstein=wasserstein,
        C2ST_LR=lambda R, C, ctx: cross_validated(R, C, lambda: LogisticRegression(C=0.1, max_iter=200, class_weight="balanced"), ctx.enc),
        C2ST_RF=forest,
        C2ST_GBDT=lambda R, C, ctx: cross_validated(R, C, lambda: boosting(len(C))),
    )


# ---------------------------------------------------------------- the repairs
def kept_columns(repair, ctx, key, cols):
    """Mask of the columns that a dropping repair keeps, or None."""
    if repair in ("rule", "random"):
        keep = screen(column_effects(ctx.past, ctx.cat))[0]
        if repair == "random":
            r = np.random.default_rng(zlib.crc32(f"periods|{key}|random columns".encode()))
            chosen = r.choice(len(keep), keep.sum(), replace=False)
            keep = np.isin(np.arange(len(keep)), chosen)
        return keep
    if repair == "names":
        return ~clock_columns(key, cols)[0]
    if repair == "time":
        flat = ctx.past.reshape(-1, ctx.past.shape[2])
        keep = np.array([not time_association(flat[:, j], ctx.cat[j]) for j in range(flat.shape[1])])
        if not keep.any():  # every column follows time: the filter leaves nothing, so the least restless column stays
            D = column_effects(ctx.past, ctx.cat)
            keep[np.argmin(np.where(np.isfinite(D), D, np.inf))] = True
        return keep
    return None


ALL16 = ("rule", "names")  # these two are also run with all 16 detectors (forward protocol)
POWER = dict(divide=1.0, half=0.5, twice=2.0, shuffled=1.0)
REPAIRS = ("rule", "names", "divide", "half", "twice", "shuffled", "matched", "large", "block", "time", "lowpc", "stable", "random")


def repaired(repair, ctx, key, cols, detectors=None):
    """Detectors that take the original rows and the original context, but work on the repaired view. None if nothing changes for this table."""
    detectors = dict(detectors or DETECTORS)
    keep = kept_columns(repair, ctx, key, cols)
    if keep is not None:
        if keep.all() or not keep.any():
            return None
        view = Columns(ctx, keep)
    elif repair == "lowpc":
        view = LowVariance(ctx)
    elif repair == "stable":
        view = Stable(ctx)
    elif repair in POWER:
        view = Divide(ctx, POWER[repair], repair == "shuffled")
        detectors = {k: f for k, f in _divided(view).items() if k in detectors}
    elif repair == "large":
        view = Large(ctx)
        detectors = {**detectors, **{k: f for k, f in _unequal().items() if k in detectors}}
    elif repair == "block":
        view = Reference(ctx)
    elif repair == "matched":
        clock = clock_columns(key, cols)[0]
        if not clock.any():
            return None
        view = Reference(ctx, clock)
    else:
        raise ValueError(repair)

    def wrap(f):
        return lambda R, C, _: f(*view.rows(R, C), view.ctx)

    return {k: wrap(f) for k, f in detectors.items()}


# ---------------------------------------------------------------- what the rule says about every table, from clean data alone
def forecast(key, name):
    """Design effects, dropped columns and predicted gain for one contrast, without running any detector or looking at the later period's drift."""
    import periods as P

    A, _, _, cat, cols, segA, segB, _ = P.contrast(key, *dict(now=(1, 2), forward=(1, 2), past=(0, 1))[name])
    fit, _, _, plan = P.layout(key, name, segA, segB)
    rows = (np.asarray(fit)[:, None] * P.CHUNK + np.arange(P.CHUNK)[None]).ravel()
    pool = np.sort(np.random.default_rng(zlib.crc32(f"periods|{key}|{name}|fit".encode())).choice(rows, min(1500, len(rows)), replace=False))
    A = np.where(np.isnan(A), np.nan_to_num(np.nanmedian(A[pool], 0)), A)
    D = column_effects(A[rows].reshape(len(fit), P.CHUNK, -1), cat)
    keep, gain = screen(D)
    return dict(D=D, keep=keep, gain=gain, cols=[c.strip() for c in cols], clock=clock_columns(key, cols)[0], sizes=sorted(plan), past_blocks=len(fit) * P.CHUNK // BLOCK)


if __name__ == "__main__":  # python repairs.py: writes the forecasts for all tables
    import csv
    import sys

    import periods as P

    new = sorted(f[:-4] for f in os.listdir(P.DATA) if f.endswith(".npz"))
    old = sorted(f[:-4] for f in os.listdir(P.OLD) if f.endswith(".npz"))
    with open(f"{P.ROOT}/tables/forecast.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow("table set contrast columns kept clock_columns predicted_gain past_blocks sizes dropped largest_kept".split())
        for part, keys in (("development", old), ("registered", new)):
            for k in keys:
                for name in ("forward", "now"):
                    z = forecast(k, name)
                    if not z["sizes"]:
                        continue
                    tag = lambda j: f"{z['cols'][j]}{'*' if z['clock'][j] else ''} {z['D'][j]:.1f}"
                    drop = [j for j in np.argsort(-np.nan_to_num(z["D"])) if not z["keep"][j]]
                    stay = [j for j in np.argsort(-np.nan_to_num(z["D"])) if z["keep"][j]][:2]
                    w.writerow([k, part, name, len(z["cols"]), int(z["keep"].sum()), int(z["clock"].sum()), f"{z['gain']:.3f}", z["past_blocks"],
                        "/".join(map(str, z["sizes"])), "; ".join(map(tag, drop)), "; ".join(map(tag, stay))])  # fmt: skip
