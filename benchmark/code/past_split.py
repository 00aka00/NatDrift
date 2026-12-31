"""Separate the effects of history length and row order.

    python past_split.py    -> tables/past_split.json

rows      past rows of the history detectors per table (minimum, median, maximum); the common detectors get at most 1,500
five      five history detectors minus the mean of the 16 common ones; order: the five minus the same five on shuffled past rows; rest: shuffled minus common
placebo   AUROC of later against earlier clean windows, by kind and the difference
Forward protocol, all columns; `large`: common detectors with 1,500 reference rows. Entries are [mean, lower, upper, tables, median].
"""

import json

import numpy as np
import pandas as pd
from fair import EVERY, HIST, entry
from history import CONTROLS
from periods import CHUNK, DATA, ROOT
from repairs_eval import SIZES, STANDARD, auroc, read, score

PAIR = dict(zip(CONTROLS, ("T2_summary", "kNN_blocks", "KS_blocks", "MMD_blocks", "W1_blocks")))

if __name__ == "__main__":
    s, E = [pd.read_csv(f"{ROOT}/tables/{f}.csv", index_col="table") for f in ("periods", "equal_reference")]
    part = lambda T: T.loc[s.index, [f"forward_{d}" for d in EVERY]].set_axis(EVERY, axis=1).astype(float)
    small, large, C = part(s), part(E), {}
    n = {k: np.load(f"{DATA}/{k}.npz")["lengths"] for k in s.index}
    forward = pd.Series({k: CHUNK * max(1, v[1] // CHUNK // 2 // 2) for k, v in n.items()})
    past = pd.Series({k: CHUNK * max(1, round(v[0] // CHUNK / 4)) for k, v in n.items()})
    C["rows|forward"], C["rows|past"] = [[int(v.min()), int(v.median()), int(v.max())] for v in (forward, past)]
    S, P = {}, {}
    for k in s.index:
        h, x = read("results_periods_history", k, "forward")[0], read("results_periods", k, "forward")[0]
        S[k] = score(h, "forward", list(CONTROLS))[list(CONTROLS)]
        each = lambda x, ds: np.mean([auroc(x[f"{m}|clean0"][ds].values, x[f"{m}|clean1"][ds].values) for m in SIZES if f"{m}|drift" in x], 0)
        ok = [d for d in STANDARD if not next(iter(x.values()))[d].isna().any()]
        P[k] = dict(history=each(h, HIST).mean(), common=each(x, ok).mean())
    S, P, five = pd.DataFrame(S).T.astype(float).mean(axis=1), pd.DataFrame(P).T, small[list(PAIR.values())].mean(axis=1)
    for tag, A in (("small", small), ("large", large)):
        common = A[STANDARD].mean(axis=1)
        C[f"{tag}|five"], C[f"{tag}|order"], C[f"{tag}|rest"] = entry(five - common), entry(five - S), entry(S - common)
    C["placebo|history"], C["placebo|common"], C["placebo|difference"] = entry(P.history), entry(P.common), entry(P.history - P.common)
    json.dump(C, open(f"{ROOT}/tables/past_split.json", "w"), indent=1)
    for k, v in C.items():
        print(k, [round(x, 3) for x in v])
