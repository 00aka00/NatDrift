"""A binary target fitted on observed history. Missing values remain unobserved."""
import numpy as np


def binary(history, values, numeric):
    history = np.asarray(history, float)
    values = np.asarray(values, float)
    obs = history[np.isfinite(history)]
    target = np.full(values.shape, np.nan, float)
    if obs.size:
        u, n = np.unique(obs, return_counts=True)
        keep = np.isfinite(values)
        target[keep] = (values[keep] > np.median(obs)) if numeric and u.size > 12 else (values[keep] == u[n.argmax()])
    return target


def has_classes(y):
    return np.unique(y[np.isfinite(y)]).size >= 2


def row_loss(ctx, x, y):
    """Missing targets never receive a loss. A class absent during fitting has probability zero."""
    out = np.full(len(y), np.nan)
    model = ctx.label_model
    if model is None:
        return out
    ok = np.isfinite(y)
    if ok.any():
        prob = model.predict_proba(ctx.fill(x[ok]))
        out[ok] = 1.0 - (prob * (y[ok, None] == model.classes_[None])).sum(axis=1)
    return out


def window_loss(loss, starts, n, min_fraction=.5):
    windows = loss[np.asarray(starts, int)[:, None] + np.arange(n)]
    count = np.isfinite(windows).sum(axis=1)
    return np.divide(np.nansum(windows, axis=1), count, out=np.full(len(count), np.nan),
                     where=(count > 0) & (count >= min_fraction*n))
