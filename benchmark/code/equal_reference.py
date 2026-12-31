"""Common and history detectors with 1,500 reference rows.

    python equal_reference.py run    -> results_periods_equal/; several processes can share the work
    python equal_reference.py        -> tables/equal_reference.csv, equal_reference.json

Windows and seeds are those of the repair `large`, whose scores for 12 detectors are read from results_periods_large/.
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import repairs
from periods import NOT_DIVIDED, ROOT, score
from scipy import stats as st

FOLDER = f"{ROOT}/results_periods_equal"
KEYS = open(f"{ROOT}/notes/registered_tables.txt", encoding="utf-8").read().split()


# quantities that depend on the reference sample alone are computed once
def quantiles_at_once():
    """scikit-learn sorts and sums a column again for each of its 254 bin edges if the rows have weights; here once per column."""
    from sklearn.ensemble._hist_gradient_boosting import binning

    if getattr(binning._weighted_percentile, "quick", False):
        return
    ranks, last = np.linspace(0, 100, num=256)[1:-1], [None, None]

    def quick(x, w, p, average=True):
        if last[0] is not x:
            cdf, top = np.cumsum(w), len(x) - 1  # x is sorted, all weights are positive
            q = ranks / 100 * cdf[-1]
            i = np.clip(np.searchsorted(cdf, q), 0, top)
            v = np.where(cdf[i] - q > np.finfo(float).eps, x[i], (x[i] + x[np.clip(i + 1, 0, top)]) / 2)
            last[:] = x, dict(zip(ranks.tolist(), v))
        return last[1][float(p)]

    quick.quick = True
    binning._weighted_percentile = quick


def quick_large(repair, ctx, key, cols, detectors=None, original=repairs.repaired):
    """`repairs.repaired("large", ...)`; IForest and BBSD score the reference rows once."""
    fs, R = original(repair, ctx, key, cols, detectors), ctx.pool.copy()
    ks = lambda a, b: st.ks_2samp(a, b, method="asymp").statistic
    if "IForest" in fs:
        a = ctx.iforest.score_samples(R)
        fs["IForest"] = lambda _, C, __: ks(a, ctx.iforest.score_samples(C))
    if "BBSD" in fs and ctx.label_model is not None:
        A = ctx.label_model.predict_proba(R)

        def bbsd(_, C, __):
            B = ctx.label_model.predict_proba(C)
            return max(ks(A[:, j], B[:, j]) for j in range(A.shape[1]))

        fs["BBSD"] = bbsd
    return fs


def run():
    from detectors import DETECTORS

    quantiles_at_once()
    repairs.repaired = quick_large
    os.makedirs(FOLDER, exist_ok=True)
    for name in ("forward", "now", "past"):
        for key in KEYS:
            target, lock = [f"{FOLDER}/{key}.{name}.{e}" for e in ("npz", "lock")]
            if os.path.exists(target):
                continue
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except (FileExistsError, PermissionError):
                continue
            t = time.time()
            try:
                use = {d: f for d, f in DETECTORS.items() if name == "past" or d in NOT_DIVIDED}
                out, at, cols, _ = score(key, name, use, light={"now": "usual", "past": True, "forward": False}[name], repair="large")
                np.savez_compressed(target, names=list(use), cols=cols, **out, **{f"at|{k}": v for k, v in at.items()})
                print(key, name, f"{time.time() - t:.0f}s", flush=True)
            finally:
                os.remove(lock)


def evaluate():
    from history import HISTORY
    from periods_eval import MAIN, holm, mean_ci
    from repairs_eval import STANDARD, cells, read, score as auc

    hist, rows = list(HISTORY), {}
    for key in KEYS:
        rows[key] = {}
        for name, tag in (("forward", "forward"), ("now", "usual"), ("past", "past")):
            x = read("results_periods_equal", key, name)[0]
            if name != "past":  # 12 detectors from results_periods_large, same window order
                y, a, b = read("results_periods_large", key, name)[0], *[np.load(f"{ROOT}/{f}/{key}.{name}.npz") for f in ("results_periods_equal", "results_periods_large")]
                assert all(np.array_equal(a[k], b[k]) for k in a.files if k.startswith("at|") and k in b.files) and all(len(x[k]) == len(y[k]) for k in x), key
                x = {k: pd.concat([y[k], v], axis=1)[STANDARD] for k, v in x.items()}
            bad = next(iter(x.values())).isna().any()
            use = [d for d in STANDARD if not bad[d]]
            r = pd.Series(cells(x, use)).filter(regex="^ri_").rename(lambda c: c[3:]) if name == "now" else auc(x, name, use)
            rows[key] |= {f"{tag}_{d}": r[d] for d in (*use, "average")}
            h = read("results_periods_history", key, name)[0]
            r = pd.Series(cells(h, hist)).filter(regex="^ri_").rename(lambda c: c[3:]) if name == "now" else auc(h, name, hist)
            rows[key] |= {f"{tag}_{d}": r[d] for d in hist}
    T = pd.DataFrame(rows).T
    T.to_csv(f"{ROOT}/tables/equal_reference.csv", index_label="table")
    every, C = [*STANDARD, *hist], {}
    part = {g: T[[f"{g}_{d}" for d in every]].set_axis(every, axis=1).astype(float) for g in ("forward", "past", "usual")}
    mean_rank = {g: v.rank(axis=1).mean() for g, v in part.items()}
    for g, v in mean_rank.items():
        place = v.rank(ascending=False).astype(int)
        C[f"places_{g}"], C[f"order_{g}"] = sorted(map(int, place[hist])), list(place.sort_values().index)
        print(g, C[f"places_{g}"], part[g].mean().sort_values(ascending=False).round(3).head(8).to_dict(), "average16", round(T[f"{g}_average"].mean(), 3))
    rho = lambda a, b: float(st.spearmanr(a, b)[0])
    C["pooled_past"], C["pooled_usual"] = rho(mean_rank["forward"], mean_rank["past"]), rho(mean_rank["forward"], mean_rank["usual"])
    d = {f"T2_minus_average_{g}": (T[f"{g}_{MAIN}"] - T[f"{g}_average"]).dropna() for g in ("forward", "past")}
    p = holm({k: st.ttest_1samp(v, 0).pvalue for k, v in d.items()})
    for k, v in d.items():
        C[k], C[k + "_p"] = [*map(float, mean_ci(v)), len(v)], float(p[k])
    for g in ("forward", "past", "usual"):
        C[f"average_{g}"] = float(T[f"{g}_average"].mean())
    json.dump(C, open(f"{ROOT}/tables/equal_reference.json", "w"), indent=1)
    print(json.dumps(C, indent=0))


if __name__ == "__main__":
    run() if sys.argv[1:2] == ["run"] else evaluate()
