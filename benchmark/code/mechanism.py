"""Measured quantities of the efficiency proposition, one line per table: python mechanism.py [development]

gain    root mean square over mean of the design effects (past clean rows only)
ratio   signal-to-noise ratio of block weights over row weights, from design effects D and measured drift energies e:
        (sum e/D / sqrt(p)) / (sum e / sqrt(sum D^2))
slope   least-squares slope of log e on log D over the encoded columns (the exponent a of the proposition), if there are four or more columns
Writes tables/mechanism[_dev].csv. Uses no detector.
"""
import csv
import os
import sys

import numpy as np

import periods as P
from detectors import Context

COLUMNS = "table", "gain", "ratio", "slope", "median_D", "max_D", "columns"


def measure(key, n=100):
    A, B, _, cat, _, segA, segB, _ = P.contrast(key, 1, 2)
    fit = P.layout(key, "now", segA, segB)[0]
    past = (np.asarray(fit)[:, None] * P.CHUNK + np.arange(P.CHUNK)[None]).ravel()
    some = np.sort(np.random.default_rng(0).choice(past, min(1500, len(past)), replace=False))
    ctx = Context(A[some], cat, None)
    means = lambda X: X[: len(X) // n * n].reshape(-1, n, X.shape[1]).mean(1)
    E = ctx.enc(A[past]).astype(float)
    v = E.var(0)
    ok = v > 1e-4
    D = n * means(E)[:, ok].var(0, ddof=1) / v[ok]
    e = n * ((means(ctx.enc(B).astype(float))[:, ok] - E[:, ok].mean(0)) ** 2).mean(0) / v[ok] - D
    e, D = np.maximum(e, 0), np.maximum(D, 1e-6)
    gain = np.sqrt((D**2).mean()) / D.mean()
    ratio = (e / D).sum() / np.sqrt(len(D)) / (e.sum() / np.sqrt((D**2).sum())) if e.sum() > 0 else np.nan
    slope = np.polyfit(np.log(D + 1e-3), np.log(e + 0.1), 1)[0] if len(D) > 3 else np.nan
    return key, gain, ratio, slope, np.median(D), D.max(), len(D)


if __name__ == "__main__":
    development = sys.argv[1:] == ["development"]
    folder = P.OUT + "_dev" if development else P.OUT
    keys = sorted(f[: -len(".now.npz")] for f in os.listdir(folder) if f.endswith(".now.npz"))
    with open(os.path.join(P.ROOT, "tables", "mechanism_dev.csv" if development else "mechanism.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for key in keys:
            w.writerow([x if isinstance(x, (str, int)) else f"{x:.6g}" for x in measure(key)])
            print(key, flush=True)
