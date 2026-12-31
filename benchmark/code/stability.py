"""Stability of design effects on clean reference records: python stability.py -> tables/stability.csv

The design effect of each column is estimated from the past chunks used by `divide` (blocks of 100 rows), the later half of the reference
period, a random half of the past chunks, and blocks of 50 and 300 rows. The file gives the rank correlation over columns between the first
estimate and each of the others, and the predicted gain rms(D)/mean(D).
"""

import csv
import os

import numpy as np
import periods as P
from repairs import column_effects
from scipy.stats import spearmanr


def gain(D):
    D = D[np.isfinite(D)]
    D = np.maximum(D, 0.1 * np.median(D))
    return np.sqrt((D**2).mean()) / D.mean()


if __name__ == "__main__":
    new = sorted(f[:-4] for f in os.listdir(P.DATA) if f.endswith(".npz"))
    old = sorted(f[:-4] for f in os.listdir(P.OLD) if f.endswith(".npz"))
    with open(f"{P.ROOT}/tables/stability.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        kinds = ("later", "half", "blocks50", "blocks300")
        w.writerow(["table", "set", "columns", "past_blocks", "gain", *[f"{a}_{k}" for k in kinds for a in ("rho", "gain")]])
        for part, keys in (("development", old), ("registered", new)):
            for k in keys:
                A, _, _, cat, cols, segA, segB, _ = P.contrast(k, 1, 2)
                fit, _, halves, plan = P.layout(k, "forward", segA, segB)
                if not plan:
                    continue
                A = np.where(np.isnan(A), np.nan_to_num(np.nanmedian(A, 0)), A)
                rows = lambda c: A[(np.asarray(c)[:, None] * P.CHUNK + np.arange(P.CHUNK)[None]).ravel()].reshape(len(c), P.CHUNK, -1)
                r = np.random.default_rng(0)
                D = column_effects(rows(fit), cat)
                other = dict(later=column_effects(rows(halves[1]), cat), half=column_effects(rows(r.choice(fit, max(1, len(fit) // 2), replace=False)), cat),
                             blocks50=column_effects(rows(fit), cat, 50), blocks300=column_effects(rows(fit), cat, 300))  # fmt: skip
                out = [k, part, len(cols), len(fit) * P.CHUNK // 100, f"{gain(D):.3f}"]
                for q in kinds:
                    ok = np.isfinite(D) & np.isfinite(other[q])
                    out += [f"{spearmanr(D[ok], other[q][ok])[0]:.3f}", f"{gain(other[q]):.3f}"]
                w.writerow(out)
