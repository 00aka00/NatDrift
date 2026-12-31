"""Artificial drift generators. All take a drift-free batch or pool drawn from the reference domain.

Cell-editing (EDIT): overwrite cells of a clean batch. The edited rows need not exist in the domain.
Row-preserving (ROWS): change only WHICH real rows are drawn, so every emitted row was really observed.
Three severities each; severity only sets difficulty, comparisons are made at matched difficulty (see analyse.py).
"""

import numpy as np


def _cols(r, idx, frac):
    if not len(idx):
        return idx  # no column of this type: the batch stays as it is
    return r.choice(idx, max(1, int(round(frac * len(idx)))), replace=False)


# ---------- cell editing: f(batch, ctx, severity, rng) ----------
def noise(B, ctx, s, r):
    B = B.copy()
    num = np.nonzero(ctx.num)[0]
    for j in _cols(r, num, 0.5):
        B[:, j] += r.normal(0, (0.25, 0.5, 1.0)[s] * ctx.sd[j], len(B))
    return B


def shift(B, ctx, s, r):
    B = B.copy()
    num = np.nonzero(ctx.num)[0]
    for j in _cols(r, num, 0.33):
        B[:, j] += (0.1, 0.25, 0.5)[s] * ctx.sd[j]
    return B


def scale(B, ctx, s, r):
    B = B.copy()
    num = np.nonzero(ctx.num)[0]
    for j in _cols(r, num, 0.33):
        B[:, j] *= (1.1, 1.3, 1.6)[s]
    return B


def shuffle(B, ctx, s, r):
    """Permute columns within the batch: marginals untouched, dependence destroyed."""
    B = B.copy()
    for j in _cols(r, np.arange(B.shape[1]), (0.15, 0.34, 0.6)[s]):
        B[:, j] = r.permutation(B[:, j])
    return B


def swap(B, ctx, s, r):
    """Swap the contents of two columns of the same type for a fraction of rows."""
    B = B.copy()
    pool = [i for i in (np.nonzero(ctx.num)[0], np.nonzero(ctx.cat)[0]) if len(i) > 1]
    if not pool:
        return B
    i, j = r.choice(pool[0] if len(pool) == 1 or r.random() < 0.7 else pool[1], 2, replace=False)
    m = r.random(len(B)) < (0.1, 0.3, 1.0)[s]
    B[np.ix_(m, [i, j])] = B[np.ix_(m, [j, i])]
    return B


def missing(B, ctx, s, r):
    """A sensor/field stops reporting for some rows and is filled with the reference median."""
    B = B.copy()
    for j in _cols(r, np.arange(B.shape[1]), 0.33):
        B[r.random(len(B)) < (0.05, 0.15, 0.4)[s], j] = ctx.med[j]
    return B


# ---------- row preserving: f(pool, y, ctx, severity, rng) -> sampling weights over pool rows ----------
def _mix(m, e):
    """Mixture (1-e)*P + e*P(.|region) written as row weights."""
    m = m.astype(float)
    return (1 - e) / len(m) + e * m / max(m.sum(), 1)


EPS = (0.15, 0.35, 0.7)


def tilt_column(P, y, ctx, s, r):
    j = r.integers(P.shape[1])
    x = P[:, j] + 1e-9 * r.random(len(P))
    if ctx.cat[j]:
        v = r.permutation(np.unique(P[:, j]))
        x = np.argsort(v)[np.searchsorted(np.sort(v), P[:, j])] + 0.5 * r.random(len(P))
    z = np.argsort(np.argsort(x)) / len(x) - 0.5
    return np.exp(r.choice([-1, 1]) * (1.0, 2.0, 4.0)[s] * z)


def tilt_direction(P, y, ctx, s, r):
    E = ctx.enc(P)
    z = (E - E.mean(0)) @ r.normal(size=E.shape[1])
    z = np.argsort(np.argsort(z)) / len(z) - 0.5
    return np.exp((1.0, 2.0, 4.0)[s] * z)


def cluster(P, y, ctx, s, r):
    """Oversample one cluster of the reference domain (centres fitted once per task, several granularities)."""
    c = ctx.centres[r.integers(len(ctx.centres))]
    E = ctx.enc(P)
    l = ((c**2).sum(1)[None] - 2 * E @ c.T).argmin(1)
    return _mix(l == r.choice(l), EPS[s])


def subgroup(P, y, ctx, s, r):
    """Oversample a conjunction of two conditions around a random row, keeping 5-30% of rows."""
    for _ in range(50):
        a = P[r.integers(len(P))]
        m = np.ones(len(P), bool)
        for j in r.choice(P.shape[1], min(2, P.shape[1]), replace=False):
            if ctx.cat[j]:
                m &= P[:, j] == a[j]
            else:
                q = (P[:, j] < a[j]).mean()
                lo, hi = np.quantile(P[:, j], [max(0, q - 0.2), min(1, q + 0.2)])
                m &= (P[:, j] >= lo) & (P[:, j] <= hi)
        if 0.05 <= m.mean() <= 0.3:
            break
    return _mix(m, EPS[s])


def neighbourhood(P, y, ctx, s, r):
    E = ctx.enc(P)
    d = ((E - E[r.integers(len(E))]) ** 2).sum(1)
    return _mix(d <= np.quantile(d, 0.1), EPS[s])


def label(P, y, ctx, s, r):
    """Label shift: oversample one class (tilt by target when there is one)."""
    available = np.unique(y[np.isfinite(y)])
    if not len(available):
        raise ValueError("Label shift requires observed targets")
    return _mix(y == r.choice(available), EPS[s])


EDIT = dict(noise=noise, shift=shift, scale=scale, shuffle=shuffle, swap=swap, missing=missing)
ROWS = dict(
    tilt_column=tilt_column,
    tilt_direction=tilt_direction,
    cluster=cluster,
    subgroup=subgroup,
    neighbourhood=neighbourhood,
    label=label,
)


def draw_edit(f, P, y, ctx, s, n, r):
    return f(P[r.choice(len(P), n, replace=False)], ctx, s, r)


def draw_rows(f, P, y, ctx, s, n, r):
    w = f(P, y, ctx, s, r)
    return P[r.choice(len(P), n, replace=False, p=w / w.sum())]


# ---------- mechanism probe: the same edits, but every edited cell is moved to the nearest value seen in the reference ----------
def _snapped(f):
    def g(B, ctx, s, r):
        E = f(B, ctx, s, r)
        for j in np.nonzero((E != B).any(0))[0]:
            u = ctx.support[j]
            m = E[:, j] != B[:, j]
            p = np.clip(np.searchsorted(u, E[m, j]), 1, max(1, len(u) - 1))
            if len(u) > 1:
                E[m, j] = np.where(E[m, j] - u[p - 1] < u[p] - E[m, j], u[p - 1], u[p])
        return E

    return g


SNAP = dict(noise_snap=_snapped(noise), shift_snap=_snapped(shift), scale_snap=_snapped(scale))
