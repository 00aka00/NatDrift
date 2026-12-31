"""Detector rankings, seasonal comparisons and alarm rates.

    python panel.py    -> tables/season.csv, alarms.csv, development_scores.csv, panel.json

season       forward protocol with drifted windows from the later half of P3 only. Reference rows come from the first half of P2 and clean windows from
             the second, so both kinds of judged windows then lie at the same time of the year
alarms       share of later clean and of drifted windows above the threshold that gives 5% alarms on the earlier clean windows, per detector
development  the 32 tables of the earlier study: other publishers, other years, no table in common
intervals    of the agreement of two mean rankings: bootstrap over tables; and with the tables split, one half for each ranking
Entries with four numbers are [mean, lower, upper, tables].
"""

import json
import os

import numpy as np
import pandas as pd
from analyse import auroc
from history import CONTROLS, HISTORY
from periods_eval import MAIN, mean_ci
from repairs_eval import ROOT, SIZES, STANDARD, TWELVE, cells, level, read, score, standardise
from scipy import stats as st

EVERY = [*STANDARD, *HISTORY]
# Of the 12 tables with an average above .9 in the forward protocol, those with a change of recording between P2 and P3:
# sources counted (ucdp), method of location and earth model (geonet), a new kind of production (energinet), new categories of vehicles (rdw).
RECORDING = ["ucdp_ged_events", "geonet_quakes", "energinet_settlement", "netherlands_rdw_vehicles"]
rho = lambda a, b: float(st.spearmanr(a, b)[0])
mean_rank = lambda T: T[EVERY].astype(float).rank(axis=1).mean()


def entry(v):
    v = pd.Series(v).dropna().astype(float)
    return [*map(float, mean_ci(v)), len(v), float(st.ttest_1samp(v, 0).pvalue)]


def agreement(A, B, draws=2000):
    """Rank correlation of two mean rankings with a bootstrap interval over tables, and with one half of the tables for each."""
    A, B = [T[EVERY].astype(float).rank(axis=1).values for T in (A, B.loc[A.index])]
    r, n, boot, split = np.random.default_rng(0), len(A), [], []
    for _ in range(draws):
        i = r.integers(0, n, n)
        boot.append(rho(np.nanmean(A[i], 0), np.nanmean(B[i], 0)))
        i = r.permutation(n)
        split.append(rho(np.nanmean(A[i[: n // 2]], 0), np.nanmean(B[i[n // 2 :]], 0)))
    return dict(value=rho(np.nanmean(A, 0), np.nanmean(B, 0)), interval=np.quantile(boot, [0.025, 0.975]).tolist(), other_tables=float(np.mean(split)))


def both(key, folder="results_periods", contrast="forward"):
    x, h = read(folder, key, contrast)[0], read(folder + "_history", key, contrast)[0]
    return None if x is None or h is None else {k: pd.concat([x[k][STANDARD], h[k][list(HISTORY)]], axis=1) for k in x if k in h}


def season(key):
    """AUROC of every detector and of the averages, drifted windows from the later half of P3; alarm rates of every detector with all windows."""
    x, z = both(key), np.load(f"{ROOT}/results_periods/{key}.forward.npz")
    rows, a, b = np.load(f"{ROOT}/data/periods/{key}.npz")["lengths"][2], [], []
    more = {rep: read("results_periods", key, "forward", rep)[0] for rep in ("divide", "rule")}
    for n in SIZES:
        if f"{n}|drift" not in x:
            continue
        late = z[f"at|{n}|drift"] >= rows / 2
        cal, clean, drift = [x[f"{n}|{k}"] for k in ("clean0", "clean1", "drift")]
        if late.any():
            r = pd.Series(auroc(clean.values.astype(float), drift[late].values.astype(float)), EVERY)
            use = [d for d in TWELVE if not cal[d].isna().any()]
            full = [d for d in STANDARD if not cal[d].isna().any()]
            for tag, y, ds in (("none", x, use), ("none16", x, full), ("divide", more["divide"], use), ("rule", more["rule"], full)):
                c, u, v = [y[f"{n}|{k}"][ds].values.astype(float) for k in ("clean0", "clean1", "drift")]
                r[tag] = float(auroc(standardise(c, u).mean(1)[:, None], standardise(c, v[late]).mean(1)[:, None])[0])
            a.append(r)
        for d in EVERY:
            if not cal[d].isna().any():
                t = level(cal[d].values.astype(float))
                b.append(dict(detector=d, false=(clean[d] > t).mean(), detected=(drift[d] > t).mean(), detected_late=(drift[d][late] > t).mean() if late.any() else np.nan))
    return pd.concat(a, axis=1).mean(axis=1), pd.DataFrame(b).groupby("detector").mean()


if __name__ == "__main__":
    s = pd.read_csv(f"{ROOT}/tables/periods.csv", index_col="table")
    R = pd.read_csv(f"{ROOT}/tables/periods_ranks.csv").set_index(["evaluation", "table"])
    U = pd.read_csv(f"{ROOT}/tables/usual_scores.csv", index_col="table")
    hist, C = list(HISTORY), {}
    places = lambda T: sorted(map(int, mean_rank(T).rank(ascending=False)[hist]))
    forward = s[["forward_" + d for d in EVERY]].set_axis(EVERY, axis=1).astype(float)

    for tag, a, b in (("past", "consecutive", "past"), ("usual", "consecutive", "usual")):
        C[f"agreement_{tag}"] = agreement(R.loc[a], R.loc[b])
    C["agreement_forward_past"], C["agreement_forward_usual"] = agreement(forward, R.loc["past"]), agreement(forward, R.loc["usual"])
    # history detectors fitted on shuffled rows (available for five of the seven)
    shuffled = {("T2_summary" if q[0] == "T" else q.replace("_shuffled", "_blocks")): q for q in CONTROLS}
    one_to_one = [*STANDARD, *shuffled]
    near = lambda T: rho(T.rank(axis=1).mean(), R.loc["consecutive"][one_to_one].astype(float).rank(axis=1).mean())
    M = U[[*STANDARD, *shuffled.values()]].astype(float).set_axis(one_to_one, axis=1)  # all by AUROC in the usual protocol
    C["matched_usual_21"], C["as_is_usual_21"] = near(M), near(U[one_to_one].astype(float))

    # how large is the lead, in AUROC
    lead = forward[hist].mean(axis=1)
    C["lead_kind"], C["lead_chart_forest"] = entry(lead - forward[STANDARD].mean(axis=1)), entry(forward[MAIN] - forward.C2ST_RF)
    C["lead_kind_forest"] = entry(lead - forward.C2ST_RF)
    V = U[EVERY].astype(float)
    C["lead_kind_usual"] = entry(V[hist].mean(axis=1) - V[STANDARD].mean(axis=1))

    # season
    S, A = zip(*[season(k) for k in s.index])
    S, A = pd.DataFrame(S, s.index), pd.concat(A, keys=s.index, names=["table"])
    S.to_csv(f"{ROOT}/tables/season.csv", index_label="table")
    A.to_csv(f"{ROOT}/tables/alarms.csv")
    C["season_places"], C["season_mean"] = places(S), S.mean().round(4).to_dict()
    C["season_agreement_past"], C["season_agreement_usual"], C["season_agreement_forward"] = agreement(S, R.loc["past"]), agreement(S, R.loc["usual"]), agreement(S, forward)
    C["season_divide"], C["season_rule"] = entry(S["divide"] - S["none"]), entry(S["rule"] - S["none16"])
    C["season_lead_kind"], C["season_lead_chart_forest"], C["season_chart_average"] = entry(S[hist].mean(axis=1) - S[STANDARD].mean(axis=1)), entry(S[MAIN] - S.C2ST_RF), entry(S[MAIN] - S["none16"])
    for tag, T in (("forward", forward), ("season", S)):
        m = T[EVERY].mean(axis=1)
        C[f"below_half_{tag}"], C[f"below_six_{tag}"], C[f"above_95_{tag}"] = int((m < 0.5).sum()), int((m < 0.6).sum()), int((m > 0.95).sum())
    seen = s[STANDARD].astype(float).mean(axis=1) > 0.6
    C["season_places_easy"], C["forward_places_easy"], C["season_places_event"], C["season_places_scheduled"] = places(S[seen]), places(forward[seen]), places(S[s.kind == "event"]), places(S[s.kind == "scheduled"])
    C["alarms"] = A.groupby("detector").mean().round(4).T.to_dict()

    # development tables
    dev = {}
    for f in sorted(os.listdir(f"{ROOT}/results_periods_dev_history")):
        if not f.endswith(".npz"):
            continue
        key, name = f[:-4].rsplit(".", 1)
        x = both(key, "results_periods_dev", name)
        if x is None:
            continue
        use = [d for d in EVERY if not next(iter(x.values()))[d].isna().any()]
        if name == "forward":
            r = pd.Series(dtype=float)
            for n in [n for n in SIZES if f"{n}|drift" in x]:
                r = pd.concat([r, pd.Series(auroc(x[f"{n}|clean1"][use].values.astype(float), x[f"{n}|drift"][use].values.astype(float)), use, name=n)], axis=1) if len(r) else pd.Series(auroc(x[f"{n}|clean1"][use].values.astype(float), x[f"{n}|drift"][use].values.astype(float)), use, name=n).to_frame()
            dev[("forward", key)] = r.mean(axis=1).to_dict()
        else:
            std, his = [d for d in use if d in STANDARD], [d for d in use if d in HISTORY]
            c = {**cells({k: v[std] for k, v in x.items()}, std), **cells({k: v[his] for k, v in x.items()}, his)}
            dev[("usual", key)] = {d: c.get("ri_" + d, np.nan) for d in use}
            c = {**(score({k: v[std] for k, v in x.items()}, "now", std)), **(score({k: v[his] for k, v in x.items()}, "now", his))}
            dev[("consecutive", key)] = {d: c.get(d, np.nan) for d in use}
    V = pd.DataFrame(dev).T.reindex(columns=EVERY)
    V.to_csv(f"{ROOT}/tables/development_scores.csv", index_label=["evaluation", "table"])
    for g in ("forward", "consecutive", "usual"):
        T = V.loc[g].dropna(how="all")
        C[f"dev_{g}_tables"], C[f"dev_{g}_places"] = len(T), places(T)
        for h in ("consecutive", "past", "usual"):
            C[f"dev_{g}_with_new_{h}"] = rho(mean_rank(T), mean_rank(R.loc[h]))
    C["dev_forward_with_dev_usual"] = rho(mean_rank(V.loc["forward"].dropna(how="all")), mean_rank(V.loc["usual"].dropna(how="all")))
    # without the tables listed in RECORDING or with a mean AUROC above .9
    T = pd.read_csv(f"{ROOT}/tables/repairs.csv", low_memory=False)
    T = T[T.contrast == "forward"].pivot(index="table", columns="repair", values="average12").astype(float)
    full = s["average"].astype(float)
    C["solved_tables"] = int((full > 0.9).sum())
    for tag, keep in (("recording", ~s.index.isin(RECORDING)), ("solved", (full <= 0.9).values)):
        k = s.index[keep]
        C[f"without_{tag}"] = dict(tables=len(k), places=places(R.loc["consecutive"].loc[k]), places_forward=places(forward.loc[k]), past=rho(mean_rank(R.loc["consecutive"].loc[k]), mean_rank(R.loc["past"].loc[k])),
                                   usual=rho(mean_rank(R.loc["consecutive"].loc[k]), mean_rank(R.loc["usual"].loc[k])), divide=entry((T["divide"] - T["none"]).loc[k]), lead_kind=entry((lead - forward[STANDARD].mean(axis=1)).loc[k]))  # fmt: skip
    json.dump(C, open(f"{ROOT}/tables/panel.json", "w"), indent=1)
    for k, v in C.items():
        print(k, json.dumps(v))
