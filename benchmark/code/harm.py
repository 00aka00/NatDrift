"""Do drift scores flag windows with a high prediction loss?

    python harm.py development | python harm.py    -> tables/harm_dev.csv | tables/harm.csv

Forward protocol. A random forest is fitted on the fitting chunks in the first half of the reference period. The loss of a window is the
mean of 1 - p(true class) over observed labels. A window needs at least half of its labels, a table at least ten calibration windows.
For the average of the 12 detectors, with and without each repair:
  rank      Spearman correlation of the statistic with the loss over all test windows
  within    the same over the windows of the later period
  harmful   AUROC for windows whose loss exceeds 95% of the calibration windows (at least 5 windows of each kind)
Values are means over window sizes. `error_clean` and `error_drift` are the mean losses of the two kinds of windows.
"""

import os
import sys

import numpy as np
import pandas as pd
import periods as P
from detectors import Context
from target_masks import binary, has_classes, row_loss, window_loss
from repairs import REPAIRS
from repairs_eval import ROOT, SIZES, TWELVE, level, read, standardise
from scipy import stats as st


def later_label(key):
    """Label of the current period under the rule that `periods.contrast` applies to the reference period."""
    if not os.path.exists(f"{P.DATA}/{key}.npz"):
        return np.load(f"{P.OLD}/{key}.npz")["yB"][: P.MAX_ROWS]
    z = np.load(f"{P.DATA}/{key}.npz")
    if "y" not in z.files:
        return None
    end = np.cumsum(z["lengths"])
    ref, cur = [z["y"].astype(float)[end[k] - z["lengths"][k] : end[k]] for k in (1, 2)]
    return binary(ref, cur, z["y_numeric"]) if np.isfinite(ref).any() else None


def valid_windows(errors, early_min=10):
    """The loss threshold only sees eligible calibration blocks."""
    early, clean, later = errors
    early = early[np.isfinite(early)]
    if len(early) < early_min:
        return None
    valid = (np.isfinite(clean), np.isfinite(later))
    if not all(mask.any() for mask in valid):
        return None
    return early, clean[valid[0]], later[valid[1]], valid


def block_losses(e, at, n, min_fraction=.5):
    return valid_windows([window_loss(e[part], at[f"{n}|{group}"], n, min_fraction)
                          for group, part in (("clean0", 0), ("clean1", 0), ("drift", 1))])


def errors(key):
    """1 - p(true class) for every row of both periods, model fitted on clean rows of the first half of the reference period."""
    A, B, y, cat, cols, segA, segB, _ = P.contrast(key, 1, 2)
    yB = later_label(key)
    fit, *_ = P.layout(key, "forward", segA, segB)
    rows = (np.asarray(fit)[:, None] * P.CHUNK + np.arange(P.CHUNK)[None]).ravel()
    if yB is None or not has_classes(y[rows]):
        return None
    ctx = Context(A[rows], cat, y[rows])
    return row_loss(ctx, A, y), row_loss(ctx, B, yB)


def one(folder, key):
    e = errors(key)
    if e is None:
        return []
    z = np.load(f"{ROOT}/{folder}/{key}.forward.npz")
    at = {k[3:]: z[k] for k in z.files if k.startswith("at|")}
    plain, out = read(folder, key, "forward")[0], []
    for rep in (None, *REPAIRS):
        x = plain if rep is None else read(folder, key, "forward", rep)[0]
        if x is None:
            continue
        per = []
        for n in SIZES:
            if f"{n}|drift" not in x:
                continue
            err = block_losses(e, at, n)
            if err is None:
                continue
            cal, clean, drift = [x[f"{n}|{w}"][TWELVE].values for w in ("clean0", "clean1", "drift")]
            clean, drift = clean[err[3][0]], drift[err[3][1]]
            s = np.r_[standardise(cal, clean).mean(1), standardise(cal, drift).mean(1)]
            u = np.r_[err[1], err[2]]
            bad = u > level(err[0])
            r = dict(rank=st.spearmanr(s, u)[0], within=st.spearmanr(s[len(clean) :], err[2])[0], error_clean=err[1].mean(), error_drift=err[2].mean(), share=bad.mean())
            if min(bad.sum(), (~bad).sum()) >= 5:
                r["harmful"] = (st.rankdata(s)[bad].sum() - bad.sum() * (bad.sum() + 1) / 2) / (bad.sum() * (~bad).sum())
            per.append(r)
        if per:
            out.append(dict(table=key, repair=rep or "none", **pd.DataFrame(per).mean().to_dict()))
    return out


if __name__ == "__main__":
    dev = sys.argv[1:] == ["development"]
    folder, tag = ("results_periods_dev", "_dev") if dev else ("results_periods", "")
    keys = sorted(f[:-12] for f in os.listdir(f"{ROOT}/{folder}") if f.endswith(".forward.npz"))
    rows = []
    for k in keys:
        rows += one(folder, k)
        print(k, flush=True)
    T = pd.DataFrame(rows).set_index(["repair", "table"])
    T.to_csv(f"{ROOT}/tables/harm{tag}.csv")
    from periods_eval import mean_ci

    print(len(T.loc["none"]), "tables; error clean, drifted", T.loc["none"][["error_clean", "error_drift", "share"]].mean().round(3).to_dict())
    for q in ("rank", "within", "harmful"):
        for rep in T.index.unique(0):
            d = (T.loc[rep, q] - T.loc["none", q]).dropna()
            print(f"{q:8s} {rep:9s} {T.loc[rep, q].mean():.3f}", "" if rep == "none" else f"change {[round(v, 3) for v in mean_ci(d)]} p {st.ttest_1samp(d, 0).pvalue:.4f} n {len(d)} better {(d > 0).sum()} worse {(d < 0).sum()}")
