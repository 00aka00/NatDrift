"""Detector scores without clock columns.

    python no_clock.py run    -> results_periods_no_clock/; several processes can share the work
    python no_clock.py        -> tables/no_clock.csv, no_clock.json

The 26 tables listed in clock_columns.json are scored without these columns. The 16 common detectors use 1,500 reference rows. For the
other 41 tables the scores of equal_reference.py apply.
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import repairs
from equal_reference import KEYS, quantiles_at_once
from periods import ROOT, score
from scipy import stats as st

FOLDER = f"{ROOT}/results_periods_no_clock"
CLOCK = [k for k in KEYS if json.load(open(repairs.CLOCK_FILE, encoding="utf-8")).get(k)]


def without_clock(repair, ctx, key, cols, detectors=None):
    from history import HISTORY

    keep = repairs.kept_columns("names", ctx, key, cols)
    assert keep.any() and not keep.all(), key
    view = repairs.Columns(ctx, keep)
    c, R0, last = view.ctx, ctx.pool[:, keep].copy(), [None, None]
    unequal, ks = repairs._unequal(), lambda a, b: st.ks_2samp(a, b, method="asymp").statistic
    fs = {d: f if d in HISTORY else unequal.get(d, f) for d, f in detectors.items()}
    a = c.iforest.score_samples(R0)
    fs["IForest"] = lambda _, C, __: ks(a, c.iforest.score_samples(C))  # the reference rows are scored once
    if c.label_model is not None:
        A = c.label_model.predict_proba(R0)

        def bbsd(_, C, __):
            B = c.label_model.predict_proba(C)
            return max(ks(A[:, j], B[:, j]) for j in range(A.shape[1]))

        fs["BBSD"] = bbsd

    def window(C):  # detectors share distances and p-values if they get the same arrays
        if last[0] is not C:
            last[:] = C, C[:, keep]
        return last[1]

    return {d: (lambda f: lambda R, C, _: f(R0, window(C), c))(fs[d]) for d in detectors}


def run(names=("forward", "past", "now"), keys=CLOCK, folder=FOLDER):
    from detectors import DETECTORS
    from history import HISTORY

    quantiles_at_once()
    repairs.repaired = without_clock
    os.makedirs(folder, exist_ok=True)
    every = {**DETECTORS, **HISTORY}
    for name in names:
        for key in keys:
            target, lock = [f"{folder}/{key}.{name}.{e}" for e in ("npz", "lock")]
            if os.path.exists(target):
                continue
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except (FileExistsError, PermissionError):
                continue
            t = time.time()
            try:
                out, at, cols, _ = score(key, name, every, light="usual" if name == "now" else True, repair="names")
                np.savez_compressed(target, names=list(every), cols=cols, **out, **{f"at|{k}": v for k, v in at.items()})
                print(key, name, f"{time.time() - t:.0f}s", flush=True)
            finally:
                os.remove(lock)


def evaluate():
    from fair import EVERY, HIST, entry, leads, places, rho
    from periods_eval import holm
    from repairs_eval import STANDARD, cells, read, score as auc

    E = pd.read_csv(f"{ROOT}/tables/equal_reference.csv", index_col="table").loc[KEYS].astype(float)
    for key in CLOCK:
        for name, tag in (("forward", "forward"), ("past", "past"), ("now", "usual")):
            x = read("results_periods_no_clock", key, name)[0]
            old = np.load(f"{ROOT}/results_periods{'_equal' if name == 'past' else ''}/{key}.{name}.npz")
            new = np.load(f"{FOLDER}/{key}.{name}.npz")
            assert all(np.array_equal(old[k], new[k]) for k in new.files if k.startswith("at|") and k in old.files), key
            for ds in (STANDARD, HIST):
                y = {k: v[ds] for k, v in x.items()}
                use = [d for d in ds if not next(iter(y.values()))[d].isna().any()]
                r = pd.Series(cells(y, use)).filter(regex="^ri_").rename(lambda c: c[3:]) if name == "now" else auc(y, name, use)
                for d in (*use, *(["average"] if ds is STANDARD else [])):
                    E.loc[key, f"{tag}_{d}"] = r[d]
    E.to_csv(f"{ROOT}/tables/no_clock.csv", index_label="table")
    part = {g: E[[f"{g}_{d}" for d in EVERY]].set_axis(EVERY, axis=1) for g in ("forward", "past", "usual")}
    ranks = {g: v.rank(axis=1).mean() for g, v in part.items()}
    C = {f"places_{g}": places(v) for g, v in part.items()}
    C |= {f"agreement_{g}": rho(ranks["forward"], ranks[g]) for g in ("past", "usual")}
    p = {}
    for g in ("forward", "past"):
        L = leads(part[g], part["usual"], E[f"{g}_average"])
        for tag, keep in (("all", E.index), ("clock", CLOCK)):
            C |= {f"{tag}|{g}|{k}": entry(v[keep]) for k, v in L.items()}
        p[g] = st.ttest_1samp(L["kinds"].dropna(), 0).pvalue
    C["holm"] = {k: float(v) for k, v in holm(p).items()}
    json.dump(C, open(f"{ROOT}/tables/no_clock.json", "w"), indent=1)
    for k, v in C.items():
        print(k, [round(x, 3) for x in v] if isinstance(v, list) else v)


if __name__ == "__main__":
    run() if sys.argv[1:2] == ["run"] else evaluate()
