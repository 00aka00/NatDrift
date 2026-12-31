"""Prediction loss and the scores of each of the 23 detectors.

    python harm_all.py    -> tables/harm_all.csv, harm_all.json

Model, loss, windows and measures are those of harm.py. Scores are read from results_periods/ and results_periods_history/.
"""

import json

import numpy as np
import pandas as pd
from harm import errors, block_losses
from history import HISTORY
from periods_eval import MAIN, holm, mean_ci
from repairs_eval import ROOT, SIZES, STANDARD, TWELVE, level, read, standardise
from scipy import stats as st

DEFAULT = "T2_blocks"  # the detector that leads on the other tables, for every table (tables/yardsticks.json)


def one(key, folder="results_periods"):
    e = errors(key)
    if e is None:
        return []
    z = np.load(f"{ROOT}/{folder}/{key}.forward.npz")
    x, h = read(folder, key, "forward")[0], read(folder + "_history", key, "forward")[0]
    at = {k[3:]: z[k] for k in z.files if k.startswith("at|")}
    per = []
    for n in SIZES:
        if f"{n}|drift" not in x:
            continue
        kinds = ("clean0", "clean1", "drift")
        err = block_losses(e, at, n)
        if err is None:
            continue
        v = [pd.concat([x[f"{n}|{w}"][STANDARD], h[f"{n}|{w}"][list(HISTORY)]], axis=1) for w in kinds]
        for q, use in (("average12", TWELVE), ("average16", STANDARD)):
            use = [d for d in use if not v[0][d].isna().any()]
            for w in (2, 1, 0):
                v[w][q] = standardise(v[0][use].values, v[w][use].values).mean(1)
        v[1], v[2] = v[1].loc[err[3][0]], v[2].loc[err[3][1]]
        u = np.r_[err[1], err[2]]
        bad = u > level(err[0])
        for d in v[0].columns:
            s = np.r_[v[1][d], v[2][d]].astype(float)
            if np.isnan(s).any():
                continue
            r = dict(table=key, detector=d, rank=st.spearmanr(s, u)[0], within=st.spearmanr(v[2][d], err[2])[0])
            if min(bad.sum(), (~bad).sum()) >= 5:
                r["harmful"] = (st.rankdata(s)[bad].sum() - bad.sum() * (bad.sum() + 1) / 2) / (bad.sum() * (~bad).sum())
            per.append(r)
    if not per:
        return []
    return [dict(zip(("table", "detector"), k), **g[["rank", "within", "harmful"]].mean().to_dict()) for k, g in pd.DataFrame(per).reindex(columns=["table", "detector", "rank", "within", "harmful"]).groupby(["table", "detector"])]


def report(T):
    R = pd.read_csv(f"{ROOT}/tables/periods_ranks.csv").set_index(["evaluation", "table"])
    every, C = [*STANDARD, *HISTORY], {}
    old = pd.read_csv(f"{ROOT}/tables/harm.csv").set_index(["repair", "table"]).loc["none"]
    print("largest difference to harm.py", float((T.loc["average12", ["rank", "within", "harmful"]] - old[["rank", "within", "harmful"]]).abs().max().max()))
    tests = {}
    for q in ("harmful", "rank", "within"):
        W = T[q].unstack(0)
        usual = pd.Series({k: W.loc[k, R.loc[("usual", k), every].astype(float).idxmax()] for k in W.index})
        both = {"T2_minus_average": W[MAIN] - W.average16, "default_minus_choice": W[DEFAULT] - usual}
        for k, v in both.items():
            v = v.dropna()
            C[f"{q}_{k}"] = [*map(float, mean_ci(v)), len(v)]
            tests[f"{q}_{k}"] = st.ttest_1samp(v, 0).pvalue
        C[f"{q}_mean"], C[f"{q}_choice"] = W.mean().sort_values(ascending=False).round(4).to_dict(), float(usual.mean())
        place = W[every].rank(axis=1).mean()  # BBSD needs a label and is missing for tables without one, which are not judged here
        C[f"{q}_places"] = sorted(map(int, place.rank(ascending=False)[list(HISTORY)]))
        for g in ("usual", "consecutive"):
            C[f"{q}_agreement_{g}"] = float(st.spearmanr(place, R.loc[g][every].astype(float).rank(axis=1).mean()[every])[0])
    first = {k: p for k, p in tests.items() if not k.startswith("within")}
    for k, p in {**holm(first), **{k: p for k, p in tests.items() if k not in first}}.items():
        C[k + "_p"] = float(p)
    json.dump(C, open(f"{ROOT}/tables/harm_all.json", "w"), indent=1)
    print(json.dumps(C, indent=0))


if __name__ == "__main__":
    KEYS, rows = open(f"{ROOT}/notes/registered_tables.txt", encoding="utf-8").read().split(), []
    for k in KEYS:
        rows += one(k)
        print(k, flush=True)
    T = pd.DataFrame(rows).set_index(["detector", "table"])
    T.to_csv(f"{ROOT}/tables/harm_all.csv")
    report(T)
