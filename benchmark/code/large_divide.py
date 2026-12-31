"""The two design-effect repairs with 1,500 reference rows.

    python large_divide.py run [divide|rule]    -> results_periods_large_<repair>/; several processes can share the work
    python large_divide.py                      -> tables/large_divide.csv

The baseline is the repair `large` (results_periods_large/), with the same windows and seeds. 12 detectors, P2 to P3, forward and usual
protocol (random windows, injected drift).
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import repairs
from periods import NOT_DIVIDED, ROOT, score
from scipy import stats as st

REPAIRS = ("divide", "rule")
FOLDER = f"{ROOT}/results_periods_large"
KEYS = open(f"{ROOT}/notes/registered_tables.txt", encoding="utf-8").read().split()


def on_top_of_large(repair, ctx, key, cols, detectors=None):
    """The detectors behind `divide` or `rule`, with the rows on which the context was fitted as the one reference sample."""
    if repair == "rule":
        keep = repairs.kept_columns("rule", ctx, key, cols)
        if keep.all() or not keep.any():
            return None
        view = repairs.Columns(ctx, keep)
        fs = {**detectors, **{k: f for k, f in repairs._unequal().items() if k in detectors}}
        R0, window = ctx.pool[:, keep].copy(), lambda C: C[:, keep]
    else:
        view = repairs.Divide(ctx)
        fs = {k: f for k, f in repairs._divided(view).items() if k in detectors}
        fs |= {k: f for k, f in repairs._unequal().items() if k in ("MMD", "Energy", "kNN", "C2ST_LR")}  # these see the weighted encoding
        sd, D = ctx.sd, view.D

        def wasserstein(R, C, c):
            o, q = [], (np.arange(len(C)) + 0.5) / len(C)
            for j in range(R.shape[1]):
                if c.cat[j]:
                    v = c.levels[j]
                    d = 0.5 * np.abs((R[:, [j]] == v).mean(0) - (C[:, [j]] == v).mean(0)).sum()
                else:
                    d = np.abs(np.quantile(R[:, j], q) - np.sort(C[:, j])).mean() / sd[j]
                o.append(d / np.sqrt(D[j]))
            return np.mean(o)

        fs["Wasserstein"] = wasserstein
        R0, window = ctx.pool.copy(), lambda C: C
    last = [None, None]

    def rows(C):  # detectors share distances and p-values if they get the same arrays
        if last[0] is not C:
            last[:] = C, window(C)
        return last[1]

    return {k: (lambda f: lambda R, C, _: f(R0, rows(C), view.ctx))(fs[k]) for k in detectors}


def run(names):
    from detectors import DETECTORS

    repairs.repaired = on_top_of_large
    for rep in names:
        os.makedirs(f"{FOLDER}_{rep}", exist_ok=True)
        for key in KEYS:
            for name in ("forward", "now"):
                target, lock = [f"{FOLDER}_{rep}/{key}.{name}.{e}" for e in ("npz", "lock")]
                if os.path.exists(target):
                    continue
                try:
                    os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
                except (FileExistsError, PermissionError):
                    continue
                t = time.time()
                try:
                    use = {d: f for d, f in DETECTORS.items() if d not in NOT_DIVIDED}
                    out, at, cols, gain = score(key, name, use, light=name == "now" and "usual", repair=rep)
                    if out is None:
                        np.savez_compressed(target, names=[], cols=cols, unchanged=True)
                    else:
                        np.savez_compressed(target, names=list(use), cols=cols, expected_gain=gain, **out, **{f"at|{k}": v for k, v in at.items()})
                    print(rep, key, name, f"{time.time() - t:.0f}s", flush=True)
                finally:
                    os.remove(lock)


def evaluate():
    from periods_eval import holm, mean_ci
    from repairs_eval import TWELVE, cells, read, score as auc

    rows = {}
    for key in KEYS:
        rows[key] = {}
        for name in ("forward", "now"):
            base = read("results_periods_large", key, name)[0]
            bad = next(iter(base.values())).isna().any()
            use = [d for d in TWELVE if not bad[d]]
            value = lambda x: auc(x, name, use)["average12"] if name == "forward" else cells(x, use).get("ri_average12", np.nan)
            rows[key][f"{name}_large"] = value(base)
            for rep in REPAIRS:
                z = np.load(f"{FOLDER}_{rep}/{key}.{name}.npz")
                x = base if "unchanged" in z.files else {k: pd.DataFrame(z[k].astype(float), columns=[str(n) for n in z["names"]]) for k in z.files if "|" in k and not k.startswith("at|")}
                rows[key][f"{name}_{rep}"] = value(x)
    T = pd.DataFrame(rows).T
    T.to_csv(f"{ROOT}/tables/large_divide.csv", index_label="table")
    d = {(name, rep): (T[f"{name}_{rep}"] - T[f"{name}_large"]).dropna() for rep in REPAIRS for name in ("forward", "now")}
    p = holm({k: st.ttest_1samp(v, 0).pvalue for k, v in d.items()})
    for k, v in d.items():
        print(k, np.round(mean_ci(v), 3), f"Holm p {p[k]:.4f}, up {(v > 0).sum()} down {(v < 0).sum()}, tables {len(v)}")
    print(T.mean().round(3).to_dict())


if __name__ == "__main__":
    run(sys.argv[2:] or REPAIRS) if sys.argv[1:2] == ["run"] else evaluate()
