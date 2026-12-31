"""Exploratory predictors of detector rankings on individual tables.

    python yardsticks.py    -> tables/yardsticks.json

Reads tables/*.csv (run periods_eval.py and usual_scores.py first) and the stored statistics. Entries are [mean, lower, upper, tables].

previous   the ranking on the previous dated change of the same table (P1 to P2) as a guide to the ranking on P2 to P3, in the form of P4:
           guide from all windows against each half of the consecutive windows
other      the mean ranking on the other tables as a guide
default    the detector that leads on the other tables, used on this one, against the choice of the usual protocol on this one
ordered    five history detectors that learn from past blocks in their order, against the same detectors on shuffled past rows, in the forward
           protocol and in the four cells -> tables/ordered.csv
later      drifted windows from the later half of P3 only
large      two-sample detectors with 1,500 reference rows next to the history detectors
"""

import json

import numpy as np
import pandas as pd
from analyse import EDIT, auroc
from history import CONTROLS, HISTORY
from periods import NOT_DIVIDED
from periods_eval import MAIN, ROOT, SIZES, guide, load, mean_ci, standardise
from scipy import stats as st


def entry(v):
    v = pd.Series(v).dropna().astype(float)
    return [*map(float, mean_ci(v)), len(v)]


def pair(v, name, C):
    """A difference over tables with its p-value (paired t-test, uncorrected)."""
    v = pd.Series(v).dropna().astype(float)
    C[name], C[name + "_p"] = entry(v), float(st.ttest_1samp(v, 0).pvalue)


rho = lambda a, b: st.spearmanr(np.asarray(a, float), np.asarray(b, float), nan_policy="omit")[0]


def halves(key):
    """Scores of all detectors: on two halves of the consecutive windows that share nothing, as in P4; with injected drift; on random windows."""
    names, x = load("results_periods", key, "now")
    out = [], []
    for n in SIZES:
        if f"{n}|drift" in x:
            d = x[f"{n}|drift"]
            c = len(d) // 2
            out[0].append(auroc(x[f"{n}|clean0"], d[:c]))
            out[1].append(auroc(x[f"{n}|clean1"], d[c:]))
    injected = guide({g: [(x[f"{n}|clean{h}"], x[f"{n}|{g}:{i}:{h}"]) for h in (0, 1) for n in SIZES for i in range(3) if f"{n}|{g}:{i}:{h}" in x] for g in EDIT})
    random = guide({(n, i): [(x[f"{n}|random|clean"], x[f"{n}|random|drift:{i}"])] for n in (100, 300) if f"{n}|random|clean" in x for i in range(4)})
    return [dict(zip(names, v)) for v in (np.mean(out[0], 0), np.mean(out[1], 0), injected, random)]


def split_p3(key):
    """Forward protocol with drifted windows from the earlier and from the later half of P3: average of 12 without repair and behind `divide`, T2 chart."""
    z, h = np.load(f"{ROOT}/results_periods/{key}.forward.npz"), np.load(f"{ROOT}/results_periods_history/{key}.forward.npz")
    q = np.load(f"{ROOT}/results_periods_divide/{key}.forward.npz")
    q = z if "unchanged" in q.files else q
    rows = np.load(f"{ROOT}/data/periods/{key}.npz")["lengths"][2]
    out = {}
    for n in SIZES:
        if f"{n}|drift" not in z.files:
            continue
        late = z[f"at|{n}|drift"] >= rows / 2
        for tag, a in (("none", z), ("divide", q)):
            i = [j for j, d in enumerate(a["names"]) if str(d) not in NOT_DIVIDED]
            cal, clean, d = [a[f"{n}|{k}"][:, i].astype(float) for k in ("clean0", "clean1", "drift")]
            clean, d = [standardise(cal, v).mean(1)[:, None] for v in (clean, d)]
            for part, keep in (("early", ~late), ("late", late)):
                if keep.any():
                    out.setdefault(f"{tag}_{part}", []).append(float(auroc(clean, d[keep])[0]))
        j = [str(d) for d in h["names"]].index(MAIN)
        if late.any():
            out.setdefault("T2_late", []).append(float(auroc(h[f"{n}|clean1"][:, [j]].astype(float), h[f"{n}|drift"][late][:, [j]].astype(float))[0]))
    return {k: np.mean(v) for k, v in out.items()}


if __name__ == "__main__":
    s = pd.read_csv(f"{ROOT}/tables/periods.csv", index_col="table")
    T = pd.read_csv(f"{ROOT}/tables/repairs.csv").set_index(["contrast", "repair", "table"])
    U = pd.read_csv(f"{ROOT}/tables/usual_scores.csv", index_col="table")
    R = pd.read_csv(f"{ROOT}/tables/periods_ranks.csv").set_index(["evaluation", "table"])
    D = json.load(open(f"{ROOT}/tables/periods.json"))["detectors"][:23]
    hist, C = list(HISTORY), {}
    *H, INJECTED, RANDOM = [pd.DataFrame(v, s.index) for v in zip(*[halves(k) for k in s.index])]
    seen = s[D[:16]].astype(float).mean(axis=1) > 0.6  # the tables on which drift is easiest to see, as in checks_periods.py

    # previous change, usual protocol, other tables
    for tag, names in (("16", D[:16]), ("23", D)):
        near = {}
        for g in ("usual", "past"):
            near[g] = pd.Series({k: np.mean([rho(R.loc[(g, k), names], h.loc[k, names]) for h in H]) for k in s.index})
        near["halves"] = pd.Series({k: rho(H[0].loc[k, names], H[1].loc[k, names]) for k in s.index})
        for g in ("consecutive", "usual"):  # mean ranks of the other tables
            r = R.loc[g][names].rank(axis=1)
            near["other_" + g] = pd.Series({k: np.mean([rho(r.drop(k).mean(), h.loc[k, names]) for h in H]) for k in s.index})
        for g, v in near.items():
            C[f"{g}_{tag}"], C[f"{g}_{tag}_easy"] = entry(v), entry(v[seen])
        for a, b in (("past", "usual"), ("halves", "past"), ("other_consecutive", "usual"), ("other_consecutive", "other_usual"), ("other_consecutive", "past")):
            pair(near[a] - near[b], f"{a}_minus_{b}_{tag}", C)
            pair((near[a] - near[b])[seen], f"{a}_minus_{b}_{tag}_easy", C)
        C[f"usual_on_past_{tag}"] = entry({k: rho(R.loc[("usual", k), names], R.loc[("past", k), names]) for k in s.index})
        mean = lambda g: R.loc[g][names].rank(axis=1).mean()
        C[f"pooled_past_{tag}"], C[f"pooled_usual_{tag}"], C[f"pooled_usual_past_{tag}"] = rho(mean("consecutive"), mean("past")), rho(mean("consecutive"), mean("usual")), rho(mean("past"), mean("usual"))
    for g in ("past", "consecutive", "forward", "usual"):
        place = R.loc[g][D].rank(axis=1).mean().rank(ascending=False).astype(int)
        C[f"places_{g}"] = sorted(map(int, place[hist]))

    # one default for all tables, chosen on the other tables (dated drift, consecutive records)
    fw = s[["forward_" + d for d in D]].set_axis(D, axis=1).astype(float)
    r = R.loc["consecutive"][D].rank(axis=1)
    for tag, names in (("16", D[:16]), ("23", D)):
        chosen = {k: r.drop(k)[names].mean().idxmax() for k in s.index}
        C[f"default_{tag}"] = pd.Series(chosen).value_counts().to_dict()
        value = pd.Series({k: fw.loc[k, d] for k, d in chosen.items()})
        C[f"default_{tag}_score"] = float(value.mean())
        pair(value - s.forward_choice_usual, f"default_{tag}_minus_choice", C)

    # learning from past blocks in their order against shuffled rows
    pairs = {(q.replace("_shuffled", "_summary") if q[0] == "T" else q.replace("_shuffled", "_blocks")): q for q in CONTROLS}
    each = dict(consecutive=lambda q: s[q], forward=lambda q: s["forward_" + q], injected=lambda q: INJECTED[q], random=lambda q: RANDOM[q], usual=lambda q: U[q])
    per_table = {}
    for g, get in each.items():
        d = pd.DataFrame({a: get(a).astype(float) - get(b).astype(float) for a, b in pairs.items()})
        per_table[g] = d.mean(axis=1)
        pair(per_table[g], f"ordered_{g}", C)
        C[f"ordered_{g}_up"] = int((d.mean(axis=1) > 0).sum())
        for a in d:
            pair(d[a], f"ordered_{g}_{a}", C)

    pd.DataFrame(per_table).to_csv(f"{ROOT}/tables/ordered.csv", index_label="table")

    # drifted windows from the later half of P3
    P = pd.DataFrame({k: split_p3(k) for k in s.index}).T.astype(float)
    C["later_none"], C["later_early"] = float(P.none_late.mean()), float(P.none_early.mean())
    pair(P.divide_late - P.none_late, "later_divide", C)
    pair(P.T2_late - P.none_late, "later_T2", C)

    # large reference sample
    twelve = [d for d in D[:16] if d not in NOT_DIVIDED]
    L = T.loc[("forward", "large")][twelve].astype(float).join(fw[hist])
    V = T.loc[("now", "large")][["ri_" + d for d in twelve]].set_axis(twelve, axis=1).astype(float).join(U[hist])
    place = L.rank(axis=1).mean().rank(ascending=False).astype(int)
    C["large_places"] = sorted(map(int, place[hist]))
    C["large_usual_places"] = sorted(map(int, V.rank(axis=1).mean().rank(ascending=False).astype(int)[hist]))
    C["large_agreement"] = entry({k: rho(L.loc[k], V.loc[k]) for k in s.index})
    pair(fw[MAIN] - T.loc[("forward", "large"), "average12"].astype(float), "T2_minus_large_average12", C)

    json.dump(C, open(f"{ROOT}/tables/yardsticks.json", "w"), indent=1)
    for k, v in C.items():
        print(k, [round(q, 3) if isinstance(q, float) else q for q in v] if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v)
