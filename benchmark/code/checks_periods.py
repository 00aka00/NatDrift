"""Exploratory checks of the original period comparisons.

    python checks_periods.py    -> tables/checks_periods.json

Reads tables/*.csv (run periods_eval.py, mechanism.py and usual_scores.py first) and, for the split halves of the usual protocol, results_periods*/.
Every entry is [mean, lower, upper, tables] over tables, or a plain number.
"""

import ast
import glob
import json

import numpy as np
import pandas as pd
from history import CONTROLS, HISTORY
from periods_eval import EDIT, MAIN, ROOT, guide, load, mean_ci
from scipy import stats as st

A = "average12"


def entry(v):
    v = pd.Series(v).dropna().astype(float)
    return [*map(float, mean_ci(v)), len(v)]


def agreement(a, b, names, other=None):
    """Spearman correlation per table between two frames tables x detectors."""
    keys = a.index.intersection(b.index)
    return pd.Series({k: st.spearmanr(a.loc[k, names].astype(float), b.loc[k, other or names].astype(float), nan_policy="omit")[0] for k in keys})


def random_within_day():
    """Tables whose source gives only the day (or month, or quarter), so that the loader puts records inside it in random order; read from the loaders."""
    found = []
    for path in glob.glob(f"{ROOT}/code/sources_*.py"):
        text = open(path, encoding="utf-8").read()
        for f in ast.parse(text).body:
            if isinstance(f, ast.FunctionDef) and f.decorator_list and any(w in ast.get_source_segment(text, f) for w in ("coarse(", "lexsort(")):
                found.append(f.name)
    return sorted(found)


def usual_halves(keys, D):
    """Scores of all detectors in the usual protocol from the even and from the odd windows."""
    out = [{}, {}]
    for key in keys:
        names, x = load("results_periods", key, "now")
        rs = [n for n in (100, 300) if f"{n}|random|clean" in x]
        for h in (0, 1):
            out[h][key] = dict(zip(names, guide({g: [(x[f"{n}|random|clean"][h::2], x[f"{n}|random|{g}:{s}"][h::2]) for n in rs for s in range(3)] for g in EDIT})))
    return [pd.DataFrame(v).T[D] for v in out]


if __name__ == "__main__":
    s = pd.read_csv(f"{ROOT}/tables/periods.csv", index_col="table")
    T = pd.read_csv(f"{ROOT}/tables/repairs.csv").set_index(["contrast", "repair", "table"])
    U = pd.read_csv(f"{ROOT}/tables/usual_scores.csv", index_col="table")
    r = json.load(open(f"{ROOT}/tables/periods.json"))
    R = pd.read_csv(f"{ROOT}/tables/periods_ranks.csv").set_index(["evaluation", "table"])
    D = r["detectors"][:23]
    std, hist = D[:16], list(HISTORY)
    f = lambda rep, q=A: T.loc[("forward", rep), q].astype(float)
    n = lambda rep, q=A: T.loc[("now", rep), q].astype(float)
    clock, event = s.clock_columns > 0, s.kind == "event"
    C = {}

    # which detectors the usual protocol finds
    for g in ("usual", "consecutive"):
        C[f"top3_{g}"] = list(R.loc[g][std].rank(axis=1).mean().sort_values(ascending=False).index[:3])
    fw = s[["forward_" + d for d in D]].set_axis(D, axis=1).astype(float)
    C["choice_minus_random_choice"] = entry(s.forward_choice_usual - fw[std].mean(axis=1))
    C["choice_minus_forest"] = entry(s.forward_choice_usual - fw["C2ST_RF"])
    C["average_minus_choice"] = entry(f("none", "average") - s.forward_choice_usual)
    C["both_minus_average"] = entry(f("both", "average") - f("none", "average"))
    C["T2_minus_choice"] = entry(fw[MAIN] - s.forward_choice_usual)

    # agreement of rankings: split halves, groups of tables, history detectors
    a, b = usual_halves(s.index, D)
    C["usual_halves_16"], C["usual_halves_23"] = entry(agreement(a, b, std)), entry(agreement(a, b, D))
    drifts = s[std].astype(float).mean(axis=1) > 0.6
    for name, keep in dict(event=event, scheduled=~event, clock=clock, no_clock=~clock, detectable=drifts).items():
        for q in ("usual_agreement", "rho_halves", "rhoall_usual", "rhoall_halves"):
            C[f"{q}_{name}"] = entry(s.loc[keep, q])
    pairs = {(q.replace("_shuffled", "_summary") if q[0] == "T" else q.replace("_shuffled", "_blocks")): q for q in CONTROLS}
    with_past, swapped = std + list(pairs), std + list(pairs.values())
    cons = s[D].astype(float)
    C["five_history_past_blocks"] = entry(agreement(cons, U, with_past))
    C["five_history_past_random"] = entry(agreement(cons, U, with_past, swapped))
    place = U[swapped].rank(axis=1).mean().rank(ascending=False).astype(int)
    C["best_place_past_random"], C["T2_place_past_random"] = int(place[list(pairs.values())].min()), int(place["T2_shuffled"])

    # the repair
    d = f("divide") - f("none")
    C["placebo_none"], C["placebo_divide"], C["placebo_change"] = f("none", "placebo").mean(), f("divide", "placebo").mean(), entry(f("divide", "placebo") - f("none", "placebo"))
    C["false_change"], C["detected_change"] = [entry(f("divide", q) - f("none", q)) for q in ("false", "detected")]
    now = n("divide") - n("none")
    for name, keep in dict(event=event, scheduled=~event, clock=clock, no_clock=~clock).items():
        C[f"now_divide_{name}"] = entry(now[now.index.isin(s.index[keep])])
    info = {k: json.load(open(f"{ROOT}/data/periods/{k}.json", encoding="utf-8"))["domain"] for k in s.index}
    for area in sorted(set(info.values())):
        C["area " + area] = entry(d[[k for k in d.index if info[k] == area]])
    for rep in ("large", "matched", "stable", "rule"):
        C[f"{rep}_minus_divide"] = entry(f(rep) - f("divide"))
    C["windows300_minus_50"] = entry((f("divide", f"{A}@300") - f("none", f"{A}@300")) - (f("divide", f"{A}@50") - f("none", f"{A}@50")))
    C["divide_median"] = float(d.median())

    C["random_within_day"] = [k for k in random_within_day() if k in s.index]
    exact = ~s.index.isin(C["random_within_day"])
    C["divide_exact_order"], C["divide_random_within_day"] = entry(d[exact]), entry(d[~exact])
    C["usual_agreement_exact_order"], C["rho_halves_exact_order"] = entry(s.usual_agreement[exact]), entry(s.rho_halves[exact])

    # the model
    x = s.gain_divide.reindex(d.index)
    for name, keep in dict(clock=clock, no_clock=~clock).items():
        k = [q for q in d.index if keep[q]]
        rho, p = st.spearmanr(x[k], d[k])
        C[f"forecast_{name}"] = [float(rho), float(p), len(k)]
    m = pd.read_csv(f"{ROOT}/tables/mechanism.csv", index_col="table")
    C["hurt"] = {k: [float(d[k]), float(m.ratio[k])] for k in d.index[d < -0.02]}
    F = pd.read_csv(f"{ROOT}/tables/forecast.csv")
    F = F[(F.set == "registered") & (F.contrast == "forward") & F.dropped.notna()]
    columns = [(t, c.strip()) for t, v in zip(F.table, F.dropped) for c in v.split(";")]  # an asterisk marks a clock column
    C["dropped"], C["dropped_clock"], C["dropped_tables"], C["dropped_tables_clock"] = len(columns), sum("*" in c for _, c in columns), len(F), len({t for t, c in columns if "*" in c})

    json.dump(C, open(f"{ROOT}/tables/checks_periods.json", "w"), indent=1)
    for k, v in C.items():
        print(k, [round(q, 3) if isinstance(q, float) else q for q in v] if isinstance(v, list) else v)
