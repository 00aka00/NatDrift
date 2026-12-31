"""Detector scores around documented events.

    python events.py build    download and prepare the tables of sources_events.py    -> data/events/
    python events.py run      score all 23 detectors; several processes can share the work    -> results_events/, results_events_large/
    python events.py          scores and tests    -> tables/events.csv, events.json

`large` drops the clock columns and gives the common detectors 1,500 reference rows (see no_clock.py).
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import periods as P
from scipy import stats as st

P.DATA = f"{P.ROOT}/data/events"
FOLDER = f"{P.ROOT}/results_events"
CLOCK_NAMES = ("hour", "weekday")
JOBS = [(big, name) for name in ("forward", "past", "now") for big in ("", "_large") if not (big and name == "now")]


def build():
    import sources_events as S

    for k in S.EVENT:
        if not os.path.exists(f"{P.DATA}/{k}.npz"):
            try:
                n, cols = P.build(k)
                print(k, n, cols, "long enough:", P.eligible(k), flush=True)
            except Exception as e:
                print(k, "FAILED", type(e).__name__, str(e)[:300], flush=True)
    json.dump(S.EVENT, open(f"{P.DATA}/events.txt", "w"), indent=1)


def tables():
    return [k for k in sorted(f[:-4] for f in os.listdir(P.DATA) if f.endswith(".npz")) if P.eligible(k)[0]]


def scored():
    """Tables with scores; the release does not hold all prepared tables."""
    return sorted({f.split(".")[0] for f in os.listdir(FOLDER) if f.endswith(".npz")})


def run(keys=None, folder=FOLDER):
    import no_clock
    import repairs
    from detectors import DETECTORS
    from equal_reference import quantiles_at_once
    from history import HISTORY

    quantiles_at_once()  # faster equivalent
    every = {**DETECTORS, **HISTORY}
    repairs.kept_columns = lambda repair, ctx, key, cols: ~np.isin(np.array(cols, str), CLOCK_NAMES)  # used by no_clock.without_clock
    repairs.repaired = no_clock.without_clock
    for big, name in JOBS:
        os.makedirs(folder + big, exist_ok=True)
        for key in keys or tables():
            target, lock = [f"{folder}{big}/{key}.{name}.{e}" for e in ("npz", "lock")]
            if os.path.exists(target):
                continue
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except (FileExistsError, PermissionError):
                continue
            t = time.time()
            try:
                out, at, cols, _ = P.score(key, name, every, light=name != "now", repair="names" if big else None)
                np.savez_compressed(target, names=list(every), cols=cols, **out, **{f"at|{k}": v for k, v in at.items()})
                print(key, name + big, f"{time.time() - t:.0f}s", flush=True)
            finally:
                os.remove(lock)


def evaluate():
    from fair import EVERY, HIST, rho
    from periods_eval import holm, mean_ci
    from repairs_eval import STANDARD, cells, read
    from repairs_eval import score as auc

    info, rows = json.load(open(f"{P.DATA}/events.txt")), {}
    for key in scored():
        r = {"kind": info[key]["kind"]}
        for big, name in JOBS:
            x = read(f"results_events{big}", key, name)[0]
            for ds in (STANDARD, HIST):
                y = {k: v[ds] for k, v in x.items()}
                use = [d for d in ds if not next(iter(y.values()))[d].isna().any()]
                for d, v in auc(y, name, use).items():
                    if d in use:
                        r[f"{name}{big}_{d}"] = v
                if name == "now":
                    for c, v in cells(y, use).items():
                        g, d = c.split("_", 1)
                        if g == "ri" and d in use:
                            r[f"usual_{d}"] = v
        rows[key] = r
    E = pd.DataFrame(rows).T
    E.to_csv(f"{P.ROOT}/tables/events.csv", index_label="table")
    num = E.drop(columns="kind").astype(float)
    part = lambda g: num.reindex(columns=[f"{g}_{d}" for d in EVERY]).set_axis(EVERY, axis=1)
    kinds = lambda v: v[HIST].mean(axis=1) - v[STANDARD].mean(axis=1)
    tests = {
        "lead": kinds(part("forward")),  # history detectors minus common ones, event
        "usual": kinds(part("usual")),  # the same in the usual protocol, on the same tables
        "excess": kinds(part("now") - part("past")),  # event minus the preceding step
    }
    more = {
        "lead_large": kinds(part("forward_large")),
        "excess_history": (part("now") - part("past"))[HIST].mean(axis=1),
        "excess_common": (part("now") - part("past"))[STANDARD].mean(axis=1),
        "chart_forest": part("forward").T2_summary - part("forward").C2ST_RF,
        "chart_forest_large": part("forward_large").T2_summary - part("forward_large").C2ST_RF,
    }
    entry = lambda v: [*map(float, mean_ci(v.dropna())), int(v.notna().sum()), int((v > 0).sum())]
    p = holm({k: st.ttest_1samp(v.dropna(), 0).pvalue for k, v in tests.items()})
    R = {k: entry(v) + [float(p[k]) if k in p else None] for k, v in (tests | more).items()}
    for kind in ("administrative", "stay at home"):
        R |= {f"{k}|{kind}": entry(v[E.kind == kind]) for k, v in (tests | more).items()}
    order = {g: part(g).rank(axis=1).mean() for g in ("forward", "past", "usual", "forward_large", "past_large")}
    main = pd.read_csv(f"{P.ROOT}/tables/periods_ranks.csv")
    main = main[main.evaluation == "consecutive"].set_index("table")[EVERY].astype(float).mean()
    R |= {f"agreement_{g}": rho(v, main) for g, v in order.items()} | {"agreement_event_usual": rho(order["forward"], order["usual"])}
    R |= {f"places_{g}": [int(q) for q in sorted(v.rank(ascending=False)[HIST])] for g, v in order.items()}
    R |= {f"mean_{g}": part(g).mean().round(4).to_dict() for g in order}
    json.dump(R, open(f"{P.ROOT}/tables/events.json", "w"), indent=1)
    for k, v in R.items():
        if not k.startswith("mean_"):
            print(k, [round(x, 3) if x is not None else None for x in v] if isinstance(v, list) else round(v, 3))


if __name__ == "__main__":
    dict(build=build, run=run).get(sys.argv[1] if sys.argv[1:] else "", evaluate)()
