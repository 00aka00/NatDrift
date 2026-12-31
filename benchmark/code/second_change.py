"""Evaluate both design-effect adjustments on the earlier P1 to P2 transition.

    python second_change.py run [divide|rule]     -> results_periods_second_<repair>/; start it several times to use several cores
    python second_change.py                       -> tables/second_change.csv, tests

Same functions, windows and seeds as `periods.py` uses for this change without repair (results_periods/<table>.past.npz), 12 detectors.
Scale from the clean windows of one half, clean windows of the other half, both directions, as in the interleaved protocol.
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from periods import NOT_DIVIDED, ROOT, score
from scipy import stats as st

REPAIRS = ("divide", "rule")
FOLDER = f"{ROOT}/results_periods_second"
KEYS = open(f"{ROOT}/notes/registered_tables.txt", encoding="utf-8").read().split()


def run(repairs):
    from detectors import DETECTORS

    for rep in repairs:
        os.makedirs(f"{FOLDER}_{rep}", exist_ok=True)
        for key in KEYS:
            target, lock = [f"{FOLDER}_{rep}/{key}.past.{e}" for e in ("npz", "lock")]
            if os.path.exists(target):
                continue
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except (FileExistsError, PermissionError):
                continue
            t = time.time()
            try:
                names = {d: f for d, f in DETECTORS.items() if d not in NOT_DIVIDED}
                out, at, cols, gain = score(key, "past", names, light=True, repair=rep)
                if out is None:
                    np.savez_compressed(target, names=[], cols=cols, unchanged=True)
                else:
                    np.savez_compressed(target, names=list(names), cols=cols, expected_gain=gain, **out, **{f"at|{k}": v for k, v in at.items()})
                print(rep, key, f"{time.time() - t:.0f}s", flush=True)
            finally:
                os.remove(lock)


def evaluate():
    from periods_eval import holm, mean_ci
    from repairs_eval import TWELVE, read, score as auc

    T = {}
    for key in KEYS:
        plain = read("results_periods", key, "past")[0]
        bad = plain[next(q for q in plain if q.endswith("|drift"))].isna().any()
        use = [d for d in TWELVE if not bad[d]]
        T[key] = dict(none=auc({k: v[use] for k, v in plain.items()}, "past", use)["average12"])
        for rep in REPAIRS:
            z = np.load(f"{FOLDER}_{rep}/{key}.past.npz")
            if "unchanged" in z.files:
                T[key][rep] = T[key]["none"]
                continue
            at = np.load(f"{ROOT}/results_periods/{key}.past.npz")
            assert all(np.array_equal(z[k], at[k]) for k in z.files if k.startswith("at|")), key  # the same windows
            x = {k: pd.DataFrame(z[k].astype(float), columns=[str(n) for n in z["names"]])[use] for k in z.files if "|" in k and not k.startswith("at|")}
            T[key][rep] = auc(x, "past", use)["average12"]
    T = pd.DataFrame(T).T
    first = pd.read_csv(f"{ROOT}/tables/repairs.csv").set_index(["contrast", "repair", "table"]).average12.astype(float)
    for rep in ("none", *REPAIRS):
        T[f"{rep}_P2P3"] = first["now", rep]
    T.to_csv(f"{ROOT}/tables/second_change.csv", index_label="table")
    d = {rep: T[rep] - T.none for rep in REPAIRS}
    p = holm({rep: st.ttest_1samp(v, 0).pvalue for rep, v in d.items()})
    for rep, v in d.items():
        both = (v + T[f"{rep}_P2P3"] - T.none_P2P3) / 2
        print(rep, "P1 to P2", np.round(mean_ci(v), 3), f"Holm p {p[rep]:.4f}, up {(v > 0).sum()} down {(v < 0).sum()} | mean of both changes", np.round(mean_ci(both), 3), f"| between the changes rho {st.spearmanr(v, T[f'{rep}_P2P3'] - T.none_P2P3)[0]:.2f}")
    print("AUROC without repair", T.none.mean().round(3))


if __name__ == "__main__":
    run(sys.argv[2:] or REPAIRS) if sys.argv[1:2] == ["run"] else evaluate()
