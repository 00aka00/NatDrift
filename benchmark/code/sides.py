"""Break down rankings by source of change and sampling scheme.

    python sides.py    -> tables/sides.json

cells      agreement of the mean ranking on consecutive records with dated drift with that in the other cells (consecutive and injected, random and
           dated, random and injected = the usual protocol) and on the earlier dated change; for all 23 detectors and for the 16 common ones, on all
           tables, on the 26 with clock columns and on the 41 without. For all tables with a bootstrap interval over tables
injection  the same for the usual protocol with one kind of injected drift only, and with one kind left out; mean AUROC of both kinds of detectors
harm       harm_all.py by clock columns: do history detectors find the windows on which a model fails? [mean, lower, upper, tables, p]
"""

import json

import numpy as np
import pandas as pd
from analyse import EDIT
from history import HISTORY
from periods_eval import MAIN, guide, load, mean_ci
from repairs_eval import ROOT, STANDARD
from scipy import stats as st

HIST = list(HISTORY)
EVERY = [*STANDARD, *HIST]
rho = lambda a, b: float(st.spearmanr(a, b, nan_policy="omit")[0])


def entry(v):
    v = v.dropna().astype(float)
    return [*map(float, mean_ci(v)), len(v), float(st.ttest_1samp(v, 0).pvalue)]


def interval(A, B, draws=2000):
    a, b, g, r = A.values, B.loc[A.index].values, np.random.default_rng(0), []
    for _ in range(draws):
        i = g.integers(0, len(a), len(a))
        r.append(rho(np.nanmean(a[i], 0), np.nanmean(b[i], 0)))
    return np.quantile(r, [0.025, 0.975]).tolist()


if __name__ == "__main__":
    s = pd.read_csv(f"{ROOT}/tables/periods.csv", index_col="table")
    R = pd.read_csv(f"{ROOT}/tables/periods_ranks.csv").set_index(["evaluation", "table"]).astype(float)
    groups, C = dict(all=s.index, clock=s.index[s.clock_columns > 0], no_clock=s.index[s.clock_columns == 0]), dict(cells={}, injection={}, harm={})

    for tag, ds in (("all23", EVERY), ("common16", STANDARD)):
        for g, keep in groups.items():
            a = R.loc["consecutive"].loc[keep, ds]
            for c in ("injected", "random", "usual", "past"):
                b = R.loc[c].loc[keep, ds]
                C["cells"][f"{tag}|{g}|{c}"] = [rho(a.mean(), b.mean()), *(interval(a, b) if g == "all" else [])]

    # the usual protocol with one kind of injection at a time
    one = {g: {} for g in EDIT}
    for key in s.index:
        names, x = load("results_periods", key, "now")
        rs = [n for n in (100, 300) if f"{n}|random|clean" in x]
        for g in EDIT:
            pairs = [(x[f"{n}|random|clean"], x[f"{n}|random|{g}:{v}"]) for n in rs for v in range(3) if f"{n}|random|{g}:{v}" in x]
            if pairs:
                one[g][key] = dict(zip(names, guide({g: pairs})))
    one = {g: pd.DataFrame(v).T.reindex(columns=EVERY).astype(float) for g, v in one.items()}
    target = R.loc["consecutive"]
    rank = lambda T, ds: T[ds].rank(axis=1).mean()
    mix = lambda gs: sum(one[g].reindex(s.index).fillna(0) for g in gs) / sum(one[g].reindex(s.index).notna().astype(float) for g in gs)
    C["check_all_kinds"] = rho(rank(mix(EDIT), EVERY), target[EVERY].mean())  # must be the agreement of the usual protocol
    for g in EDIT:
        rest = mix([h for h in EDIT if h != g])
        C["injection"][g] = dict(
            tables=len(one[g]), only=rho(rank(one[g], EVERY), target[EVERY].mean()), only_common=rho(rank(one[g], STANDARD), target[STANDARD].mean()),
            without=rho(rank(rest, EVERY), target[EVERY].mean()), without_common=rho(rank(rest, STANDARD), target[STANDARD].mean()),
            history_in_first_seven=int((rank(one[g], EVERY).rank(ascending=False)[HIST] <= 7).sum()), without_history_in_first_seven=int((rank(rest, EVERY).rank(ascending=False)[HIST] <= 7).sum()),
            history=float(one[g][HIST].mean().mean()), common=float(one[g][STANDARD].mean().mean()), forest=float(one[g].C2ST_RF.mean()), chart=float(one[g][MAIN].mean()))  # fmt: skip

    # failures of a model
    H = pd.read_csv(f"{ROOT}/tables/harm_all.csv").set_index(["detector", "table"])
    for q in ("harmful", "rank", "within"):
        W = H[q].unstack(0)
        for g, keep in groups.items():
            w = W.loc[W.index.intersection(keep)]
            C["harm"][f"{q}|{g}|kinds"] = entry(w[HIST].mean(axis=1) - w[STANDARD].mean(axis=1))
            C["harm"][f"{q}|{g}|chart_average"] = entry(w[MAIN] - w.average16)
            C["harm"][f"{q}|{g}|chart_forest"] = entry(w[MAIN] - w.C2ST_RF)
    json.dump(C, open(f"{ROOT}/tables/sides.json", "w"), indent=1)
    for a, b in C.items():
        print("\n" + a, "" if isinstance(b, dict) else round(b, 3))
        for k, v in b.items() if isinstance(b, dict) else ():
            print(" ", k, [round(x, 3) for x in v] if isinstance(v, list) else {q: round(x, 3) for q, x in v.items()})
