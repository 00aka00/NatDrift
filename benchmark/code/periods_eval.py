"""Evaluate the interleaved and forward comparisons.

    python periods_eval.py               results_periods/      -> tables/periods.json, periods.csv, periods_ranks.csv, repairs.csv
    python periods_eval.py development   results_periods_dev/  -> tables/periods_dev.json, ...

Scales, weights and selections are learned from the clean windows of one half of the reference period and evaluated on the other half, in
both directions. A detector's score on a table is its AUROC between clean and drifted windows, averaged over directions and window sizes
(50, 100, 300). Tables are the unit of all tests. Run mechanism.py first.
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats as st

warnings.filterwarnings("ignore")
from analyse import EDIT, HI, LO, ROOT, auroc
from history import CONTROLS, HISTORY
from periods import FOUR_CELLS
from repairs import REPAIRS, forecast
from repairs_eval import collect

MARGIN, SIZES = 0.02, (50, 100, 300)
MAIN, RF, FISHER = "T2_summary", "C2ST_RF", "KS_Fisher"
# Scheduled records: a row exists because a clock or a reporting date said so (sensors, hourly or daily series, panels of stations or banks).
# All other tables hold events: a row exists because something happened.
SCHEDULED = set("""
basel_road_traffic_counts beutenberg_weather_jena coal_mine_methane eccc_vancouver energinet_settlement
fdic_bank_financials flotation_plant geosphere_vienna gfz_kp_daily hk_marine_water irish_buoys isu_soil knmi_debilt
meteofrance_synop meteoswiss_bern neso_demand queensland_rocklea
rmi_humain rte_eco2mix slf_weissfluhjoch zurich_mythenquai
air_italy appliances avocado bike electricity household occupancy seoul_bike steel tetouan traffic turbine
""".split())
PANELS = {"fdic_bank_financials", "hk_marine_water", "irish_buoys", "meteofrance_synop", "basel_road_traffic_counts", "avocado"}  # several units per date
CLASSIFIERS = ["C2ST_LR", "C2ST_RF", "C2ST_GBDT"]


# one table
def standardise(cal, x):
    return np.clip((x - cal.mean(0)) / (cal.std(0) + 1e-9), -5, 5)


def weights(cal):
    """1 / row sum of |correlation| between the standardised clean statistics of the calibration half: redundant detectors share a vote."""
    c = np.nan_to_num(np.corrcoef(standardise(cal, cal).T))
    np.fill_diagonal(c, 1)
    return 1 / np.abs(c).sum(1)


def load(folder, key, contrast):
    """Statistics of the 16 detectors, the history detectors and their controls on the same windows: {condition: windows x detectors}."""
    path = f"{ROOT}/{folder}/{key}.{contrast}.npz"
    if not os.path.exists(path):
        return None, None
    a, b = np.load(path), np.load(f"{ROOT}/{folder}_history/{key}.{contrast}.npz")
    names = [str(n) for z in (a, b) for n in z["names"]]
    keys = [k for k in a.files if "|" in k and not k.startswith("at|")]
    for k in a.files:
        assert not k.startswith("at|") or np.array_equal(a[k], b[k]), (key, contrast, k)
    return names, {k: np.hstack([a[k].astype(float), b[k].astype(float)]) for k in keys}


def guide(groups):
    """Mean score per detector over settings {group: [(clean, drifted), ...]}, equal weight per group."""
    per = [np.mean([auroc(a, b) for a, b in g], axis=0) for g in groups.values() if g]
    return np.mean(per, axis=0) if per else None


level = lambda v: np.sort(v)[min(len(v), int(np.ceil(0.95 * (len(v) + 1)))) - 1]  # 5% false alarms


def operating(names, ok16, early, late, d):
    """Threshold from the early clean windows: alarms on later clean windows and on drifted windows; AUROC of late against early clean windows."""
    i = [names.index(MAIN), names.index(RF)]
    avg = [standardise(early[:, ok16], v[:, ok16]).mean(1)[:, None] for v in (early, late, d)]
    e, l, q = [np.hstack([a, v[:, i]]) for a, v in zip(avg, (early, late, d))]
    out = {}
    for j, n in enumerate(("average", "T2", "RF")):
        out |= {f"false_{n}": (l[:, j] > level(e[:, j])).mean(), f"detected_{n}": (q[:, j] > level(e[:, j])).mean(), f"unchanged_{n}": float(auroc(e[:, [j]], l[:, [j]])[0])}
    return out


def forward(folder, key):
    """Fit, history, reference sample and scale from the first half of the reference period; clean windows from its second half."""
    names, x = load(folder, key, "forward")
    if x is None:
        return None
    ok16 = ~np.isnan(x[[k for k in x if k.endswith("|drift")][0]][:, :16]).any(0)
    out = []
    for n in SIZES:
        if f"{n}|drift" in x:
            cal, ev, d = x[f"{n}|clean0"], x[f"{n}|clean1"], x[f"{n}|drift"]
            avg = [standardise(cal[:, :16][:, ok16], v[:, :16][:, ok16]).mean(1)[:, None] for v in (ev, d)]
            r = dict(zip(names, auroc(ev, d)), average=float(auroc(*avg)[0]))
            out.append(r | operating(names, np.r_[ok16, np.zeros(len(names) - 16, bool)], cal, ev, d))
    return pd.DataFrame(out).mean().to_dict() if out else None


def repair_tests(T, F, extra):
    """Hypotheses about the repairs: {name: (first, second)} per table. T: scores (repairs_eval.collect), F: scores in the forward protocol."""
    get = lambda c, rep, q: T.loc[(c, rep), q] if (c, rep) in T.index.droplevel(2) else pd.Series(dtype=float)
    f, n = lambda rep, q="average": get("forward", rep, q), lambda rep, q="average": get("now", rep, q)
    clock = extra.clock_columns.reindex(f("none").index) > 0
    A = "average12"
    P = dict(
        P1=(f("divide", A), f("none", A)),
        P2=(f("rule"), f("none")),
        S1=(n("divide", A), n("none", A)),
        S2=(n("rule", A), n("none", A)),
        S3=(f("divide", A)[~clock], f("none", A)[~clock]),
        S4=(f("divide", A), f("rule", A)),
        S5=(f("rule"), f("names")),
        S6=(f("rule", A), f("random", A)),
        S7=(f("matched", A), f("none", A)),
        S8=(f("large", A), f("none", A)),
        S9=(f("both"), F.choice_usual),
        S10=(F[MAIN], f("none")),
        S11=(F[MAIN], f("both")),
        D_both=(f("both"), f("none")),
        D_names=(f("names"), f("none")),
        S16=(f("divide", A), f("shuffled", A)),
    )
    # S18: the repair (or none; the two controls are no candidates) that the usual protocol ranks first on the same table; a tie goes to the earlier one, "none" first
    F12, U12 = T.loc["forward", A].unstack("repair"), T.loc["now", f"ri_{A}"].unstack("repair")
    options = [q for q in ("none", *REPAIRS) if q not in ("shuffled", "random") and q in F12 and q in U12 and (F12[q].notna() >= U12["none"].notna().reindex(F12.index, fill_value=False)).all()]
    chosen = {k: F12.loc[k, U12.loc[k, options].astype(float).idxmax()] for k in F12.index if k in U12.index and U12.loc[k, "none"] == U12.loc[k, "none"]}
    chosen = pd.Series(chosen, dtype=float).reindex(F12.index)
    P["S18"], P["D_chosen_repair"] = (f("divide", A), chosen), (chosen, f("none", A))
    for rep in REPAIRS:  # D_ forward, C_ consecutive and dated, CI_ consecutive and injected, RD_ random and dated, RI_ random and injected (usual)
        P[f"D_{rep}12"] = f(rep, A), f("none", A)
        for tag, q in (("C", A), ("CI", f"ci_{A}"), ("RD", f"rd_{A}"), ("RI", f"ri_{A}")):
            if tag == "RI" or rep in FOUR_CELLS:
                P[f"{tag}_{rep}"] = n(rep, q), n("none", q)
    wide = lambda rep: pd.concat([n(rep, f"{A}@100"), n(rep, f"{A}@300")], axis=1).mean(axis=1)
    for rep in ("divide", "rule"):  # what else differs between the cells: windows of 50 rows and small shares of dated rows
        P[f"D_{rep}_C_wide"], P[f"D_{rep}_CI_wide"], P[f"D_{rep}_RD_full"] = (wide(rep), wide("none")), (n(rep, f"cw_{A}"), n("none", f"cw_{A}")), (n(rep, f"rf_{A}"), n("none", f"rf_{A}"))
    for m in SIZES:
        for h, (g, rep, q) in dict(P1=(f, "divide", A), P2=(f, "rule", "average"), S1=(n, "divide", A), S2=(n, "rule", A)).items():
            P[f"D_{h}_size{m}"] = g(rep, f"{q}@{m}"), g("none", f"{q}@{m}")
    return P


def table(folder, key):
    names, x = load(folder, key, "now")
    D = names[: 16 + len(HISTORY)]  # controls come last and take part in no ranking or choice
    m = len(D)
    sizes = [n for n in SIZES if f"{n}|drift" in x]
    ok = ~np.isnan(x[f"{sizes[0]}|drift"]).any(0)
    ok16, some = ok & (np.arange(len(names)) < 16), ok & (np.arange(len(names)) < m)
    pick = lambda g, among: int(np.argmax(np.where(among & np.isfinite(g), g, -np.inf)))

    injected = [guide({g: [(x[f"{n}|clean{h}"], x[f"{n}|{g}:{s}:{h}"]) for n in sizes for s in range(3) if f"{n}|{g}:{s}:{h}" in x] for g in EDIT}) for h in (0, 1)]
    rs = [n for n in (100, 300) if f"{n}|random|clean" in x]
    random = guide({(n, k): [(x[f"{n}|random|clean"], x[f"{n}|random|drift:{k}"])] for n in rs for k in range(4)})
    usual = guide({g: [(x[f"{n}|random|clean"], x[f"{n}|random|{g}:{s}"]) for n in rs for s in range(3)] for g in EDIT})
    _, p = load(folder, key, "past")
    past = guide({n: [(np.vstack([p[f"{n}|clean0"], p[f"{n}|clean1"]]), p[f"{n}|drift"])] for n in SIZES if f"{n}|drift" in p}) if p else None

    strategies, detectors, halves, mean16 = [], [], [], []
    for n in sizes:
        clean, d = [x[f"{n}|clean{h}"] for h in (0, 1)], x[f"{n}|drift"]
        rows = []
        for h in (0, 1):
            cal, ev = clean[h], clean[1 - h]
            s = auroc(ev, d)
            a, b, c = [standardise(cal[:, ok16], v[:, ok16]) for v in (ev, d, cal)]
            one = lambda u, v: float(auroc(u[:, None], v[:, None])[0])
            w, i = weights(cal[:, ok16]), names.index(MAIN)
            order = np.argsort(-injected[h][ok16], kind="stable")
            lg = lambda v: np.log(v[:, [i]] + 1e-3)
            z = lambda v, u: standardise(c.mean(1, keepdims=True), u.mean(1, keepdims=True))[:, 0] + standardise(lg(cal), lg(v))[:, 0]
            k = [names.index(q) for q in CLASSIFIERS]
            r = dict(zip(names, s))
            r.update(
                average=one(a.mean(1), b.mean(1)),
                weighted=one(a @ w, b @ w),
                top3=one(a[:, order[:3]].mean(1), b[:, order[:3]].mean(1)),  # the rule of DecayBench ("Alert")
                top5=one(a[:, order[:5]].mean(1), b[:, order[:5]].mean(1)),
                classifiers=one(ev[:, k].max(1), d[:, k].max(1)),
                both=one(z(ev, a), z(d, b)),  # average of the 16 and the T2 chart, one vote each
                choice_injected=s[pick(injected[h], ok16)],
                choice_random=s[pick(random, ok16)] if rs else np.nan,
                choice_usual=s[pick(usual, ok16)] if rs else np.nan,
                choice_usual_any=s[pick(usual, some)] if rs else np.nan,
                choice_injected_any=s[pick(injected[h], some)],
                choice_past=s[pick(past, ok16)] if past is not None else np.nan,
                choice_past_any=s[pick(past, some)] if past is not None else np.nan,
            )
            rows.append(r)
        r = pd.DataFrame(rows).mean()
        strategies.append(r)
        detectors.append(r[names].values.astype(float))
        mean16.append(float(np.nanmean(detectors[-1][:16])))
        c = len(d) // 2
        halves.append([auroc(clean[0], d[:c]), auroc(clean[1], d[c:])])  # nothing shared, apart in time

    # false alarms and detections at a 5% threshold
    alarms = []
    for n in sizes:
        early, late, d = [x[k] for k in (f"{n}|clean0", f"{n}|clean1", f"{n}|drift")]
        row = operating(names, ok16, early, late, d)
        if n in rs:  # threshold from random windows
            r, avg = x[f"{n}|random|clean"][:, ok16], lambda cal, v: standardise(cal, v).mean(1)
            row["false_random"] = np.mean([(avg(r, v[:, ok16]) > level(avg(r, r))).mean() for v in (early, late)])
        alarms.append(row)
    later = forward(folder, key)
    if later:
        later["choice_usual"] = later[names[pick(usual, ok16)]] if rs else np.nan
    return dict(
        names=names, D=D, sizes=sizes, mean16=mean16, strategies=strategies, consecutive=np.mean(detectors, axis=0),
        guides=dict(injected=np.mean(injected, axis=0), random=random, usual=usual, past=past),
        halves=np.mean(halves, axis=0), alarms=pd.DataFrame(alarms).mean().to_dict(), forward=later,
    )  # fmt: skip


# all tables
def mean_ci(v, B=10000):
    """Mean and 95% bootstrap interval; the same draws every time, so that a comparison has one interval."""
    v, RNG = np.asarray(pd.Series(v).dropna(), float), np.random.default_rng(0)
    return [v.mean(), *np.percentile(v[RNG.integers(0, len(v), (B, len(v)))].mean(1), [2.5, 97.5])] if len(v) else [np.nan] * 3


def compare(a, b):
    """Paired difference over tables: mean, bootstrap interval, t-test (registered), sign-flip test and Wilcoxon (descriptive)."""
    d = (a - b).dropna().astype(float)
    RNG = np.random.default_rng(0)
    flips = np.array([(RNG.choice([-1, 1], len(d)) * d.values).mean() for _ in range(10000)])
    return dict(tables=len(d), difference=mean_ci(d), sd=d.std(), t=st.ttest_1samp(d, 0).pvalue, sign_flip=(1 + (np.abs(flips) >= abs(d.mean()) - 1e-12).sum()) / 10001, wilcoxon=st.wilcoxon(d).pvalue if d.any() else 1.0, wins=int((d > 0).sum()),
                losses=int((d < 0).sum()), median=d.median(), without_three_largest=d.sort_values().iloc[:-3].mean())  # fmt: skip


def wording(ci, p):
    """The registered sentence for an AUROC difference, from its interval and its Holm-adjusted p-value."""
    lo, hi = ci[1:]
    small = ", by less than .05" if hi < 0.05 else ""
    if lo > 0:
        return ("leads" if p < 0.05 else "higher, not significant after correction") + small
    if hi < 0:
        return "is worse" if p < 0.05 else "lower, not significant after correction"
    return "; ".join([t for t, c in (("not worse by more than .02", lo > -MARGIN), ("a lead of .05 or more is excluded", hi < 0.05)) if c]) or "unresolved"


def rho(a, b):
    return st.spearmanr(a, b, nan_policy="omit")[0] if a is not None and b is not None else np.nan


def holm(p):
    k = sorted(p, key=p.get)
    out, last = {}, 0
    for i, name in enumerate(k):
        last = max(last, min(1, (len(k) - i) * p[name]))
        out[name] = last
    return out


def percentile(v):
    """Rank among the detectors of one table: 1 for the best, 0 for the worst."""
    return (pd.Series(v).rank() - 1) / (np.isfinite(v).sum() - 1)


def main(folder, tag, info, keys, contrasts):
    lost = [f"{d}/{k}.{c}" for k in keys for c in contrasts for d in (folder, f"{folder}_history") if not os.path.exists(f"{ROOT}/{d}/{k}.{c}.npz")]
    lost += [f"{folder}_{rep}/{k}.{c}" for k in keys for rep in REPAIRS for c in contrasts if c != "past" and not os.path.exists(f"{ROOT}/{folder}_{rep}/{k}.{c}.npz")]
    if tag and lost:
        print("development tables, missing:", len(lost), lost[:3])
    elif lost:
        sys.exit(f"missing results, nothing analysed: {lost}")
    R = {k: table(folder, k) for k in keys}
    D, names = R[keys[0]]["D"], R[keys[0]]["names"]
    m, hist = len(D), list(HISTORY)
    s = pd.DataFrame({k: pd.DataFrame(r["strategies"]).mean() for k, r in R.items()}).T  # all settings
    band = {k: [r["strategies"][i] for i, v in enumerate(r["mean16"]) if LO <= v <= HI] for k, r in R.items()}
    b = pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in band.items() if v}).T
    f = pd.DataFrame({k: r["forward"] for k, r in R.items() if r["forward"]}).T
    ranks = {}
    for k, r in R.items():
        for g, v in dict(consecutive=r["consecutive"], **r["guides"], forward=np.array([r["forward"][n] for n in names]) if r["forward"] else None).items():
            if v is not None:
                ranks[g, k] = percentile(v[:m]).values
    ranks = pd.DataFrame(ranks, D).T
    ranks.index.names = ["evaluation", "table"]
    extra = pd.DataFrame(index=keys)
    for g in ("injected", "random", "usual", "past"):
        extra[f"rho_{g}"] = [rho(R[k]["consecutive"][:16], R[k]["guides"][g][:16] if R[k]["guides"][g] is not None else None) for k in keys]
        extra[f"rhoall_{g}"] = [rho(R[k]["consecutive"][:m], R[k]["guides"][g][:m] if R[k]["guides"][g] is not None else None) for k in keys]
    usual = lambda k, h: rho(R[k]["halves"][h][:16], R[k]["guides"]["usual"][:16]) if R[k]["guides"]["usual"] is not None else np.nan
    extra["usual_agreement"] = [np.mean([usual(k, 0), usual(k, 1)]) for k in keys]  # 16 standard detectors; both sides of P4 rest on halves of the windows
    top = lambda v: (pd.Series(v[:16]).rank(ascending=False) <= np.isfinite(v[:16]).sum() / 2).values
    fit = lambda guide, v: float(top(v)[int(np.nanargmax(guide[:16]))])
    extra["usual_winner_top_half"] = [np.mean([fit(R[k]["guides"]["usual"], h) for h in R[k]["halves"]]) if R[k]["guides"]["usual"] is not None else np.nan for k in keys]
    extra["half_winner_top_half"] = [np.mean([fit(R[k]["halves"][0], R[k]["halves"][1]), fit(R[k]["halves"][1], R[k]["halves"][0])]) for k in keys]
    extra["rho_halves"] = [rho(R[k]["halves"][0][:16], R[k]["halves"][1][:16]) for k in keys]
    extra["rhoall_halves"] = [rho(R[k]["halves"][0][:m], R[k]["halves"][1][:m]) for k in keys]
    c = pd.DataFrame({k: r["consecutive"][:m] for k, r in R.items()}, D).T
    for k in keys:  # ranking of the other tables of this study
        extra.loc[k, "rhoall_other"] = rho(c.loc[k].values, c.drop(k).rank(axis=1).mean().where(c.loc[k].notna()).values)
    for a in sorted({q for r in R.values() for q in r["alarms"]}):
        extra[f"alarm_{a}"] = [R[k]["alarms"].get(a, np.nan) for k in keys]
    extra["best_standard"], extra["best"] = c[D[:16]].max(axis=1), c.max(axis=1)
    extra["expected_gain"] = [float(np.load(f"{ROOT}/{folder}_history/{k}.now.npz")["expected_gain"]) for k in keys]
    extra["best_detector"] = c.idxmax(axis=1)
    extra["domain"] = [info.get(k, {}).get("domain", "") for k in keys]
    extra["same_season"] = [str(info.get(k, {}).get("same_season", "")) for k in keys]
    extra["kind"] = ["scheduled" if k in SCHEDULED else "event" for k in keys]
    extra = extra.join(pd.read_csv(f"{ROOT}/tables/mechanism{tag}.csv", index_col="table")[["ratio", "slope"]])
    seen = {k: forecast(k, "forward") for k in keys}
    extra["clock_columns"] = [int(seen[k]["clock"].sum()) for k in keys]
    extra["dropped"] = [int((~seen[k]["keep"]).sum()) for k in keys]
    extra["gain_rule"] = [seen[k]["gain"] for k in keys]
    finite = lambda v: v[np.isfinite(v)]
    floored = lambda v: np.maximum(finite(v), 0.1 * np.median(finite(v)))
    effect = {k: floored(v["D"]) for k, v in seen.items()}
    inter = {k: floored(forecast(k, "now")["D"]) for k in keys}  # the interleaved protocol learns from other past rows
    extra["gain_divide"] = [np.sqrt((effect[k] ** 2).mean()) / effect[k].mean() for k in keys]  # theory: consecutive windows
    extra["loss_usual"] = [(1 / inter[k]).mean() / np.sqrt((1 / inter[k] ** 2).mean()) for k in keys]  # theory: random windows
    extra["gap"] = [np.sqrt((inter[k] ** 2).mean() * (1 / inter[k] ** 2).mean()) for k in keys]  # theory: gain in consecutive over gain in random windows, any drift
    T = collect(folder, keys)
    T.to_csv(f"{ROOT}/tables/repairs{tag}.csv")
    paired = repair_tests(T, f, extra) | dict(  # hypothesis: (first, second) per table
        P4=(extra.rho_halves, extra.usual_agreement),
        S12=(f[MAIN], f.T2_shuffled), S13=(s.choice_past_any, s.choice_usual_any),
        E1=(s.average, s.choice_injected), E2=(s.average, s[RF]), E3=(s.average, s.top5),
    )  # fmt: skip
    paired = {k: v for k, v in paired.items() if (v[0] - v[1]).notna().any()}
    tests = {k: compare(*v) for k, v in paired.items()}
    gain, event = f[MAIN] - f.average, extra.kind == "event"
    for h, (a, b_) in dict(P3=("C_divide", "RI_divide"), S15=("CI_divide", "RD_divide"), D_rule_reversal=("C_rule", "RI_rule")).items():
        if a in tests and b_ in tests:  # reversal: better on consecutive and worse on random windows; both must hold
            d = pd.concat([paired[a][0] - paired[a][1], paired[b_][0] - paired[b_][1]], axis=1, keys=[0, 1]).dropna()
            ok = tests[a]["difference"][0] > 0 > tests[b_]["difference"][0]
            tests[h] = compare(d[0], d[1]) | dict(t=max(tests[a]["t"], tests[b_]["t"]) if ok else 1.0, consecutive=tests[a]["difference"], usual=tests[b_]["difference"])
    a, b_ = T.loc["forward"]["average12"].unstack("repair"), T.loc["now"]["ri_average12"].unstack("repair")  # do both protocols order the repairs alike?
    order = [q for q in ("none", *REPAIRS) if q in a and q in b_]
    both_ = [k for k in a.index if k in b_.index]
    v = pd.Series({k: rho(a.loc[k, order].values.astype(float), b_.loc[k, order].values.astype(float)) for k in both_}).dropna()
    if len(v) > 5:
        tests["D_repairs"] = dict(tables=len(v), difference=mean_ci(v), t=st.ttest_1samp(v, 0).pvalue, pooled=rho(a.loc[both_, order].mean().values, b_.loc[both_, order].mean().values))
    lift = paired["P1"][0] - paired["P1"][1]
    change = lambda k: paired[k][0] - paired[k][1] if k in paired else lift * np.nan
    for h, (q, target) in dict(S14=("gain_divide", lift), S17=("gap", change("C_divide") - change("RD_divide")), D_gap_injected=("gap", change("CI_divide") - change("RI_divide")), D_gap_consecutive=("gap", change("C_divide")), D_gap_random=("gap", change("RD_divide")), D_loss=("loss_usual", paired["RI_divide"][0] - paired["RI_divide"][1] if "RI_divide" in paired else lift * np.nan), D_rule=("gain_rule", paired["P2"][0] - paired["P2"][1])).items():
        v = pd.concat([extra[q], target], axis=1).dropna().values.astype(float)
        if len(v) > 5:
            c_, p = st.spearmanr(v)
            boot = [st.spearmanr(v[i])[0] for i in np.random.default_rng(0).integers(0, len(v), (10000, len(v)))]
            tests[h] = dict(tables=len(v), difference=[c_, *np.nanpercentile(boot, [2.5, 97.5])], t=p)
    adjusted = {}
    for g in "PSEDCR":  # three families of hypotheses; the others are descriptive
        adjusted |= holm({k: v["t"] for k, v in tests.items() if k[0] == g})
    for k, v in tests.items():
        v["holm"] = adjusted[k]
        v["outcome"] = "not resolved" if adjusted[k] >= 0.05 else "supported" if v["difference"][0] > 0 else "reversed"
        if k in paired:
            d = (paired[k][0] - paired[k][1]).dropna()
            if k != "P4":  # not an AUROC difference
                v["wording"] = wording(v["difference"], adjusted[k])
            v["event"], v["scheduled"] = [[len(u), *mean_ci(u)] if len(u) else None for u in (d[event.reindex(d.index)], d[~event.reindex(d.index)])]
    pairs = [(MAIN, "average"), (MAIN, "choice_usual_any"), (MAIN, RF), ("average", "choice_injected"), ("average", RF), ("both", "average")]
    split = lambda k, by: {str(g): [len(v), *mean_ci(v)] for g, v in (paired[k][0] - paired[k][1]).dropna().groupby(extra[by])}
    lead = lambda a, q: (s[a] - s[q]).dropna()
    res = dict(
        tables=len(keys), names=names, detectors=D,
        settings=dict(total=sum(len(r["mean16"]) for r in R.values()), too_hard=sum(v < LO for r in R.values() for v in r["mean16"]), too_easy=sum(v > HI for r in R.values() for v in r["mean16"]), below_half=sum(v < 0.5 for r in R.values() for v in r["mean16"])),
        score={w: {q: mean_ci(v[q]) for q in v} for w, v in dict(all=s, band=b, forward=f).items() if len(v)},
        mean_rank={g: ranks.loc[g].rank(axis=1, ascending=False).mean().to_dict() for g in ranks.index.unique(0)},
        order={g: ranks.loc[g].mean().rank(ascending=False).to_dict() for g in ranks.index.unique(0)},
        rho={q: mean_ci(extra[q]) for q in extra if q.startswith("rho") or q == "usual_agreement"},
        pooled_rho={
            f"{g} {w}": rho(ranks.loc["consecutive"][d].mean().values, ranks.loc[g][d].mean().values)
            for g in ranks.index.unique(0) if g != "consecutive" for w, d in dict(standard=D[:16], all=D).items()
        },
        alarms={q: mean_ci(extra[q]) for q in extra if q.startswith("alarm")},
        alarms_forward={q: mean_ci(f[q]) for q in f if q.split("_")[0] in ("false", "detected", "unchanged")}, best=extra.best_detector.value_counts().to_dict(),
        repairs={f"{c_} {rep}": {q: mean_ci(v[q]) for q in v if q != "changed" and v[q].notna().any()} for (c_, rep), v in T.groupby(level=[0, 1])},
        repair_splits={k: dict(domain=split(k, "domain"), same_season=split(k, "same_season"), kind=split(k, "kind"), changed=[len(v := (paired[k][0] - paired[k][1]).dropna()), *mean_ci(v[v != 0])], without_panels=mean_ci(v[~v.index.isin(PANELS)])) for k in ("P1", "P2", "S1", "S2") if k in paired},
        tests=tests, top_half={q: mean_ci(extra[q]) for q in ("usual_winner_top_half", "half_winner_top_half")},
        history_percentile={g: float(ranks.loc[g][hist].mean().mean()) for g in ranks.index.unique(0)}, without_panels=mean_ci(gain[~gain.index.isin(PANELS)]),
        all_against_average={q: compare(s[q], s.average) for q in s if q != "average" and s[q].notna().any()},
        big_losses={q: int((extra.best - s[q] >= 0.10).sum()) for q in s},
        sensitivity={
            f"{a} - {q}": dict(
                band=mean_ci(b[a] - b[q]) if len(b) and a in b and q in b else None, forward=mean_ci(f[a] - f[q]) if len(f) and q in f and a in f else None,
                by_domain={g: [len(v), v.mean()] for g, v in lead(a, q).groupby(extra.domain)}, domains_equal=mean_ci(lead(a, q).groupby(extra.domain).mean()),
                leave_one_domain_out=[min(x), max(x)] if len(x := [lead(a, q)[extra.domain != g].mean() for g in extra.domain.unique()]) > 1 else None,
                same_season={g: [len(v), *mean_ci(v)] for g, v in lead(a, q).groupby(extra.same_season)},
                by_size={n: mean_ci([r["strategies"][r["sizes"].index(n)][a] - r["strategies"][r["sizes"].index(n)][q] for r in R.values() if n in r["sizes"]]) for n in SIZES},
            ) for a, q in pairs if s[q].notna().any()
        },
    )  # fmt: skip
    pd.concat([s, f.add_prefix("forward_"), extra], axis=1).to_csv(f"{ROOT}/tables/periods{tag}.csv", index_label="table")
    ranks.to_csv(f"{ROOT}/tables/periods{tag}_ranks.csv")
    json.dump(res, open(f"{ROOT}/tables/periods{tag}.json", "w"), indent=1, default=float)
    return res


def show(res):
    r3 = lambda v: [round(float(i), 3) for i in v]
    print("tables", res["tables"], "settings", res["settings"])
    order, sc = res["order"], res["score"]["all"]
    print(f"{'':16s} AUROC   forward  order: " + " ".join(f"{g[:10]:>11s}" for g in order))
    for q in sorted(sc, key=lambda q: -sc[q][0]):
        print(f"{q:18s} {sc[q][0]:.3f} {res['score'].get('forward', {}).get(q, [np.nan])[0]:.3f} {res['score'].get('band', {}).get(q, [np.nan])[0]:.3f}  " + " ".join(f"{order[g].get(q, np.nan):11.0f}" for g in order), " big losses", res["big_losses"][q])
    print("rho", {k: r3(v) for k, v in res["rho"].items()})
    print("pooled rho", {k: round(v, 2) for k, v in res["pooled_rho"].items()})
    print("alarms", {k: r3(v) for k, v in res["alarms"].items()}, "best", res["best"])
    print("alarms forward", {k: r3(v) for k, v in res["alarms_forward"].items()})
    print("winner in the top half", {k: r3(v) for k, v in res["top_half"].items()}, "history percentile", {k: round(v, 3) for k, v in res["history_percentile"].items()}, "without panels", r3(res["without_panels"]))
    for k, v in res["tests"].items():
        more = f"sd {v['sd']:.3f} flip {v['sign_flip']:.4f} W {v['wilcoxon']:.4f} wins {v['wins']}/{v['losses']} without top three {v['without_three_largest']:+.3f} event {r3(v.get('event') or [])} scheduled {r3(v.get('scheduled') or [])}" if "sd" in v else ""
        print(f"{k:4s}", v["tables"], r3(v["difference"]), f"p {v['t']:.4f} HOLM {v['holm']:.4f} {v['outcome']} | {v.get('wording', '')} |", more)
    for k, v in res["sensitivity"].items():
        print(k, json.dumps({a: b for a, b in v.items()}, default=float)[:900])


if __name__ == "__main__":
    if sys.argv[1:] == ["development"]:
        old = sorted(f[:-8] for f in os.listdir(f"{ROOT}/results_periods_dev") if f.endswith(".now.npz"))
        show(main("results_periods_dev", "_dev", {k: dict(domain="scheduled" if k in SCHEDULED else "event") for k in old}, old, ["now", "forward"]))
    else:
        keys = open(f"{ROOT}/notes/registered_tables.txt", encoding="utf-8").read().split()
        crashed = f"{ROOT}/notes/crashed_tables.txt"  # tables without complete scores
        keys = [k for k in keys if not os.path.exists(crashed) or k not in open(crashed, encoding="utf-8").read().split()]
        info = {k: json.load(open(f"{ROOT}/data/periods/{k}.json", encoding="utf-8")) for k in keys}
        show(main("results_periods", "", info, keys, ["now", "past", "forward"]))
