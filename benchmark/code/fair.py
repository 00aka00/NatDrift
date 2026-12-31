"""Sensitivity of detector selection to the comparison design.

    python fair.py    -> tables/fair.json

lead      differences in AUROC, once with reference samples of the size of the window (small) and once with 1,500 reference rows (large), on both dated
          changes, for all tables and by kind of table:
              kinds   mean of the 7 history detectors - mean of the 16 common ones
              choice  T2 chart on block means - the common detector that the usual protocol ranks first on the same table with the same reference size
              forest  T2 chart on block summaries - random-forest C2ST
              average T2 chart on block summaries - average of the 16
          choice_all: as choice, but the usual protocol chooses among all 23
places    of the history detectors among all 23 by mean rank, with the share of bootstrap samples of tables in which they hold at least 4 of the first 7
cells     agreement of mean rankings between the dated drift on consecutive records and the other three cells, for all 23 and for the 16
Entries of `lead` are [mean, lower, upper, tables, median].
"""

import json

import numpy as np
import pandas as pd
from history import HISTORY
from periods_eval import MAIN, mean_ci
from repairs_eval import ROOT, STANDARD
from scipy import stats as st

HIST = list(HISTORY)
EVERY = [*STANDARD, *HIST]
rho = lambda a, b: float(st.spearmanr(a, b)[0])


def entry(v):
    v = v.dropna().astype(float)
    return [*map(float, mean_ci(v)), len(v), float(v.median())]


def pick(score, by):
    """Score of the detector that `by` ranks first, table by table."""
    best = by.astype(float).idxmax(axis=1)
    return pd.Series({k: score.loc[k, d] for k, d in best.items()}).astype(float)


def leads(A, usual, average):
    return dict(kinds=A[HIST].mean(axis=1) - A[STANDARD].mean(axis=1), choice=A.T2_blocks - pick(A, usual[STANDARD]), choice_all=A.T2_blocks - pick(A, usual[EVERY]), forest=A[MAIN] - A.C2ST_RF, average=A[MAIN] - average)


def places(A, draws=2000):
    r = A[EVERY].rank(axis=1)
    g, n = np.random.default_rng(0), []
    for _ in range(draws):
        n.append(int((r.iloc[g.integers(0, len(r), len(r))].mean().rank(ascending=False)[HIST] <= 7).sum()))
    return dict(places=sorted(map(int, r.mean().rank(ascending=False)[HIST])), share_at_least_4=float((np.array(n) >= 4).mean()), draws=np.bincount(n, minlength=8).tolist())


def cell_agreement(R, detectors, draws=2000):
    rank = {c: R.loc[c][detectors].astype(float) for c in ("consecutive", "injected", "random", "usual")}
    g, out = np.random.default_rng(0), {}
    index = [g.integers(0, len(rank["usual"]), len(rank["usual"])) for _ in range(draws)]
    for c in ("injected", "random", "usual"):
        a, b = rank["consecutive"], rank[c].loc[rank["consecutive"].index]
        boot = [rho(a.values[i].mean(0) if not a.isna().any().any() else np.nanmean(a.values[i], 0), np.nanmean(b.values[i], 0)) for i in index]
        out[c] = [rho(a.mean(), b.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()]
    return out


if __name__ == "__main__":
    s = pd.read_csv(f"{ROOT}/tables/periods.csv", index_col="table")
    E = pd.read_csv(f"{ROOT}/tables/equal_reference.csv", index_col="table").loc[s.index]
    U = pd.read_csv(f"{ROOT}/tables/usual_scores.csv", index_col="table").loc[s.index]
    R = pd.read_csv(f"{ROOT}/tables/periods_ranks.csv").set_index(["evaluation", "table"])
    part = lambda T, tag: T[[f"{tag}_{d}" for d in EVERY]].set_axis(EVERY, axis=1).astype(float)
    small, large = {"forward": part(s, "forward")}, {g: part(E, g) for g in ("forward", "past")}
    groups = dict(all=s.kind.notna(), clock=s.clock_columns > 0, no_clock=s.clock_columns == 0, event=s.kind == "event", scheduled=s.kind == "scheduled")
    C = dict(lead={}, places={}, cells={})
    for size, X, usual in (("small", small, U[EVERY].astype(float)), ("large", large, part(E, "usual"))):
        for g, A in X.items():
            average = (s if size == "small" else E)[f"{g}_average"].astype(float)
            for q, keep in groups.items():
                for k, v in leads(A, usual, average).items():
                    C["lead"][f"{size}|{g}|{q}|{k}"] = entry(v[keep])
                C["places"][f"{size}|{g}|{q}"] = places(A[keep])
    C["cells"] = {"all": cell_agreement(R, EVERY), "common": cell_agreement(R, STANDARD)}
    json.dump(C, open(f"{ROOT}/tables/fair.json", "w"), indent=1)
    for a, b in C.items():
        print("\n" + a)
        for k, v in b.items():
            print(" ", k, [round(x, 3) for x in v] if isinstance(v, list) else v)
