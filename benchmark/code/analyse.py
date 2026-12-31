"""Detector rankings on the two-period tasks.

A cell is a (task, window size, condition) triple. A detector's score in a cell is the AUROC between its statistics without and with
drift. Cells are kept when the mean AUROC over detectors lies in [LO, HI].
"""

import glob, os, sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LO, HI = 0.55, 0.95
# set to results_large for the 1000-row windows
RES = os.environ.get("NATDRIFT_RESULTS", "results")
EDIT, SNAP, ROWS = (
    ["noise", "shift", "scale", "shuffle", "swap", "missing"],
    ["noise_snap", "shift_snap", "scale_snap"],
    ["tilt_column", "tilt_direction", "cluster", "subgroup", "neighbourhood", "label"],
)


def auroc(a, b):
    """a: null (m, d), b: drift (k, d) -> (d,)"""
    m, k = len(a), len(b)
    r = rankdata(np.vstack([a, b]), axis=0)
    v = (r[m:].sum(0) - k * (k + 1) / 2) / (m * k)
    return np.where(np.isnan(a).any(0), np.nan, v)


def power(a, b):
    """Detection rate at the threshold that 5% of the no-drift draws exceed (ties count half through the jitter-free rank)."""
    q = np.nanquantile(a, 0.95, axis=0)
    return np.where(np.isnan(a).any(0), np.nan, (b > q).mean(0))


def ensemble(a, b, metric):
    """Average over detectors of the statistic standardised by no-drift draws, capped at 5 so that no single detector dominates.
    Location and scale come from one half of the no-drift draws, the comparison uses the other half (both ways, averaged)."""
    o = []
    for h in (0, 1):
        c, t = a[h::2], a[1 - h :: 2]
        m, s = c.mean(0), c.std(0) + 1e-9
        f = lambda x: np.nanmean(np.clip((x - m) / s, -5, 5), axis=1, keepdims=True)
        o.append(metric(f(t), f(b))[0])
    return np.mean(o)


from functools import lru_cache


@lru_cache(None)
def raw(f, stamp):
    z = np.load(f)
    return {k: z[k] for k in z.files}


def load(pattern="*", half=None, metric=auroc, keep=None):
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/{RES}/{pattern}.npz")):
        z = raw(f, os.path.getmtime(f))
        D = [str(v) for v in z["names"]]
        t = os.path.basename(f)[:-4]
        for key in z:
            if "|" not in key or key.endswith("null"):
                continue
            n, c = key.split("|")
            if keep and not keep(int(n), c):
                continue
            a, b = z[f"{n}|null"], z[key]
            if half is not None:
                a, b = a[half::2], b[half::2]
            g, _, s = c.partition(":")
            rows.append(dict(task=t, n=int(n), cond=g, sev=s, ENS=ensemble(a, b, metric), **dict(zip(D, metric(a, b)))))
    df = pd.DataFrame(rows)
    return df, D


def scores(df, D, lo=LO, hi=HI):
    """(task, cond) x detector: mean AUROC over informative cells."""
    m = df[D].mean(axis=1)
    return df[(m >= lo) & (m <= hi)].groupby(["task", "cond"])[D + ["ENS"]].mean()


def family(S, D, conds):
    """Average the per-injection scores of a family, per task."""
    return S[S.index.get_level_values("cond").isin(conds)].groupby("task")[D].mean()


def transfer(S, D, src):
    """src: task x detector scores. Returns per-task Spearman with natural drift and selection regret."""
    N = S.xs("natural", level="cond")[D]
    out = []
    for t in N.index.intersection(src.index):
        a, b = N.loc[t].values.astype(float), src.loc[t, D].values.astype(float)
        ok = ~np.isnan(a) & ~np.isnan(b)
        out.append(
            dict(
                task=t,
                rho=spearmanr(a[ok], b[ok])[0],
                regret=a[ok].max() - a[ok][np.argmax(b[ok])],
                random=a[ok].max() - a[ok].mean(),
                pick=np.array(D)[ok][np.argmax(b[ok])],
            )
        )
    return pd.DataFrame(out).set_index("task")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    df, D = load(sys.argv[1] if len(sys.argv) > 1 else "*")
    S = scores(df, D)
    N = S.xs("natural", level="cond")
    print("tasks", df.task.nunique(), "with informative natural cells", len(N))
    print((N * 100).round(0).to_string())
    for g in EDIT + SNAP + ROWS:
        if g in S.index.get_level_values("cond"):
            r = transfer(S, D, S.xs(g, level="cond"))
            print(
                f"{g:15s} rho {r.rho.mean():.2f} regret {r.regret.mean():.3f} random {r.random.mean():.3f}",
                r.pick.value_counts().head(3).to_dict(),
            )
    for nm, c in (("EDIT", EDIT), ("SNAP", SNAP), ("ROWS", ROWS)):
        r = transfer(S, D, family(S, D, c))
        print(
            f"== {nm} rho {r.rho.mean():.2f} regret {r.regret.mean():.3f} random {r.random.mean():.3f}",
            r.pick.value_counts().head(3).to_dict(),
        )
