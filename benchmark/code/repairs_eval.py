"""Scores of the detectors behind each repair (repairs.py). Used by periods_eval.py.

    python repairs_eval.py development     development tables

For every table, contrast and repair: AUROC of each detector, their mean (`single`) and the AUROC of the average of the standardised
statistics (`average`). `single12` and `average12` use the 12 detectors with weightable columns. `both` combines the 12 detectors after
`divide` with the other four after `rule` (forward protocol only). `average12@50` refers to one window size.

Prefixes in the interleaved protocol (`now`):
  (none)  consecutive windows, dated drift       ci_  consecutive windows, injected drift
  rd_     random windows, dated drift            ri_  random windows, injected drift (the usual protocol)
  cw_     ci_ without windows of 50 rows         rf_  rd_ with all rows from the later period
Random windows have 100 or 300 rows, and dated drift in random windows comes in four shares.
"""

import os
import sys

import numpy as np
import pandas as pd
from analyse import EDIT, ROOT, auroc
from detectors import DETECTORS
from periods import FOUR_CELLS, NOT_DIVIDED, SHARES, SIZES
from repairs import REPAIRS

STANDARD = list(DETECTORS)
TWELVE = [d for d in STANDARD if d not in NOT_DIVIDED]


def standardise(cal, x):
    return np.clip((x - cal.mean(0)) / (cal.std(0) + 1e-9), -5, 5)


def read(folder, key, contrast, repair=None):
    """{condition: DataFrame windows x detectors}, or None if the file is missing. An unchanged table gives the scores without repair."""
    path = f"{ROOT}/{folder}{'_' + repair if repair else ''}/{key}.{contrast}.npz"
    if not os.path.exists(path):
        return None, False
    z = np.load(path)
    if "unchanged" in z.files:
        return read(folder, key, contrast)[0], False
    names = [str(n) for n in z["names"]]
    return {k: pd.DataFrame(z[k].astype(float), columns=names) for k in z.files if "|" in k and not k.startswith("at|")}, True


def both(folder, key, contrast):
    a, b = read(folder, key, contrast, "divide")[0], read(folder, key, contrast, "rule")[0]
    if a is None or b is None or contrast == "now":
        return None, False
    return {k: pd.concat([a[k][TWELVE], b[k][list(NOT_DIVIDED)]], axis=1)[STANDARD] for k in a if k in b}, True


def separate(pairs, use):
    """pairs: (calibration, clean, drifted) windows. Mean AUROC per detector and of the average of the detectors in `use`."""
    out = []
    for cal, clean, drifted in pairs:
        r = pd.Series(auroc(clean.values, drifted.values), clean.columns)
        for tag, ds in (("", use), ("12", [d for d in use if d in TWELVE])):
            a, b = [standardise(cal[ds].values, v[ds].values).mean(1)[:, None] for v in (clean, drifted)]
            r[f"average{tag}"], r[f"single{tag}"] = float(auroc(a, b)[0]), r[ds].mean()
        out.append(r)
    return pd.concat(out, axis=1).mean(axis=1) if out else None


def score(x, contrast, use, sizes=SIZES):
    """Consecutive windows. Scale from the clean windows of one half, clean windows of the other half; `forward` only looks ahead."""
    pairs = []
    for n in sizes:
        if f"{n}|drift" in x:
            a, b, d = x[f"{n}|clean0"], x[f"{n}|clean1"], x[f"{n}|drift"]
            pairs += [(a, b, d)] if contrast == "forward" else [(a, b, d), (b, a, d)]
    return separate(pairs, use)


def cells(x, use):
    """The other three cells of the interleaved protocol, equal weight per kind of injection or share of drifted rows."""
    halves = lambda v: ((v[: len(v) // 2], v[len(v) // 2 :]), (v[len(v) // 2 :], v[: len(v) // 2]))
    sizes, wide = [n for n in SIZES if f"{n}|drift" in x], [n for n in (100, 300) if f"{n}|random|clean" in x]
    consecutive = lambda sizes: [[(x[f"{n}|clean{1 - h}"], x[f"{n}|clean{h}"], x[q]) for n in sizes for s in range(3) for h in (0, 1) if (q := f"{n}|{g}:{s}:{h}") in x] for g in EDIT]
    dated = [[(a, b, x[f"{n}|random|drift:{k}"]) for n in wide for a, b in halves(x[f"{n}|random|clean"])] for k in range(len(SHARES)) if f"100|random|drift:{k}" in x or f"300|random|drift:{k}" in x]
    groups = dict(
        ci=consecutive(sizes), cw=consecutive([n for n in sizes if n > 50]), rd=dated, rf=dated[-1:],
        ri=[[(a, b, x[f"{n}|random|{g}:{s}"]) for n in wide for s in range(3) for a, b in halves(x[f"{n}|random|clean"])] for g in EDIT],
    )
    out = {}
    for c, group in groups.items():
        per = [separate(pairs, use) for pairs in group if pairs]
        if per:
            out |= pd.concat(per, axis=1).mean(axis=1).add_prefix(f"{c}_").to_dict()
    return out


level = lambda v: np.sort(v)[min(len(v), int(np.ceil(0.95 * (len(v) + 1)))) - 1]  # 5% false alarms


def alarms(x, contrast, use):
    """The average of the 12 at a threshold for 5% false alarms. `false`, `detected`: threshold from earlier consecutive clean windows.
    `false_random`: false alarms on consecutive windows if the threshold comes from random clean windows."""
    out = []
    for n in SIZES:
        if f"{n}|drift" not in x:
            continue
        a, b, d = [x[f"{n}|{k}"][use].values for k in ("clean0", "clean1", "drift")]
        avg = lambda cal, v: standardise(cal, v).mean(1)
        r = dict(false=(avg(a, b) > level(avg(a, a))).mean(), detected=(avg(a, d) > level(avg(a, a))).mean())
        if f"{n}|random|clean" in x:
            c = x[f"{n}|random|clean"][use].values
            r["false_random"] = np.mean([(avg(c, v) > level(avg(c, c))).mean() for v in (a, b)])
        # placebo: later against earlier clean windows of the reference period
        r["placebo"] = float(auroc(avg(a, a)[:, None], avg(a, b)[:, None])[0])
        out.append(r)
    return pd.DataFrame(out).mean()


def collect(folder, keys, repairs=REPAIRS, contrasts=("forward", "now")):
    """Long table: one row per table, contrast and repair ("none" without repair). Missing files leave no row."""
    rows = []
    for k in keys:
        for c in contrasts:
            plain = read(folder, k, c)[0]
            if plain is None:
                continue
            bad = plain[next(q for q in plain if q.endswith("|drift"))].isna().any()
            use = [d for d in STANDARD if not bad[d]]
            for rep in (None, *repairs, "both"):
                x, changed = (plain, False) if rep is None else both(folder, k, c) if rep == "both" else read(folder, k, c, rep)
                if x is None:
                    continue
                here = [d for d in use if d in x[next(iter(x))].columns]
                r = score(x, c, here)
                r = pd.Series(dtype=float) if r is None or c == "now" and rep and rep not in FOUR_CELLS else r  # only the usual protocol was run
                if len(here) < len(use):
                    r["average"], r["single"] = np.nan, np.nan  # four detectors are missing: only the 12 can be compared
                if len(r) > 2:
                    one = {n: score(x, c, here, (n,)) for n in SIZES}
                    r = pd.concat([r, pd.Series({f"{q}@{n}": v[q] if q == "average12" or len(here) == len(use) else np.nan for n, v in one.items() if v is not None for q in ("average", "average12")})])
                r = r.to_dict() | (alarms(x, c, [d for d in here if d in TWELVE]).to_dict() if len(r) > 2 else {})
                if c == "now":
                    r |= {q: v for q, v in cells(x, here).items() if (len(here) == len(use) or not q.endswith(("average", "single"))) and (len(r) > 2 or q[:2] == "ri")}
                rows.append(dict(table=k, contrast=c, repair=rep or "none", changed=changed, **r))
    return pd.DataFrame(rows).set_index(["contrast", "repair", "table"])


if __name__ == "__main__":
    from scipy import stats as st

    dev = sys.argv[1:] == ["development"]
    folder = "results_periods_dev" if dev else "results_periods"
    keys = sorted({f.split(".")[0] for f in os.listdir(f"{ROOT}/{folder}") if f.endswith(".npz")})
    T = collect(folder, keys)
    T.to_pickle(os.path.join(os.environ.get("TEMP", "."), "repairs_dev.pkl"))
    for c in ("forward", "now"):
        for rep in (*REPAIRS, "both"):
            if (c, rep) not in T.index.droplevel(2):
                continue
            t = T.loc[c, rep]
            full = t.index
            for q in ("average", "single", "average12", "single12") + (("ci_average12", "rd_average12", "ri_average12") if c == "now" else ("placebo",)):
                if q not in t:
                    continue
                d = (t[q] - T.loc[c, "none"][q].reindex(full)).dropna()
                e = d[t.changed.reindex(d.index).astype(bool)]
                if len(e) > 2:
                    print(f"{c:8s}{rep:8s}{q:16s} tables {len(d):2d} mean {d.mean():+.3f} | changed {len(e):2d} {e.mean():+.3f} sd {e.std():.3f} p {st.ttest_1samp(e, 0).pvalue:.4f} wins {(e > 0).sum()}/{(e < 0).sum()} worst {e.min():+.2f}")
            print(f"{'':16s}alarms", {q: (round(T.loc[c, 'none'][q].reindex(full).mean(), 3), round(t[q].mean(), 3)) for q in ("false", "detected", "false_random") if q in t})
