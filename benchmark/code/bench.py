"""Score a detector or a repair on the benchmark windows.

    python bench.py --detector mymodule:my_detector [--tables nyc_x,...] [--jobs 4]
    python bench.py --repair mymodule:MyRepair      [--tables nyc_x,...] [--jobs 4]
    python bench.py --test                          run the two examples below on one table
    python bench.py --detector ... --tables development   use the development tables
    python bench.py --build sources_mine            add tables with loaders in code/sources_mine.py (see sources_*.py)

A detector is a function `f(R, C, ctx) -> float` that returns larger values for more drift. R holds the reference rows, C the window.
ctx is fitted on separate clean rows: ctx.cat, ctx.enc(X), ctx.pool and ctx.past (chunks x 600 consecutive rows x columns).

A repair is a class. `MyRepair(ctx)` sees clean rows only and sets `self.ctx`, the context passed to the detectors. `rows(R, C)` returns
the transformed reference sample and window. Repairs are applied before the 12 detectors with weightable columns.

The report covers the forward protocol, a same-season variant (drifted windows from the later half of P3), the change from P1 to P2 and
the four cells of the interleaved protocol. Baselines are the average of the 12 detectors, the T2 chart, and the random forest and the
average of the 16 detectors with 1,500 reference rows. Results are saved in results_custom/bench/.

Use --cache-tag when external weights or settings change and --refresh to recompute.
"""

import argparse
import importlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import periods as P
import repairs
import bench_cache

OUT = f"{P.ROOT}/results_custom/bench"
CELLS = dict(forward="consecutive, dated (forward)", season="the same, same season", past="consecutive, dated, P1 to P2", now="consecutive, dated", ci="consecutive, injected", rd="random, dated", ri="random, injected (usual)")


# examples
def largest_mean_gap(R, C, ctx):
    """Example of a detector: largest standardised difference of column means."""
    return np.abs(ctx.enc(R).mean(0) - ctx.enc(C).mean(0)).max()


class HalfOfTheColumns(repairs.Columns):
    """Example of a repair: keep the calmer half of the columns."""

    def __init__(self, ctx):
        D = repairs.column_effects(ctx.past, ctx.cat)
        super().__init__(ctx, np.nan_to_num(D) <= np.nanmedian(D))


# running
def folder(kind,spec,key,tag=''):
    table=os.path.join(P.DATA if is_new(key) else P.OLD,key+'.npz')
    version=bench_cache.signature(kind,spec,table,tag)
    return f"results_custom/bench/v2/{kind}/{version}"


def work(job):
    kind,spec,key,contrast,*args=job
    tag,refresh=args or ('',False)
    name=spec.split(':')[1]
    rel=folder(kind,spec,key,tag)
    version=rel.rsplit('/',1)[1]+'|'+contrast
    target=f"{P.ROOT}/{rel}/{key}.{contrast}.npz"
    names=[name] if kind=='detector' else [d for d in repairs.DETECTORS if d not in P.NOT_DIVIDED]
    if not refresh and bench_cache.valid(target,version,names):
        return key,contrast,"cached"
    thing=bench_cache.method(spec)
    if kind=='detector':
        out,at,cols,_=P.score(key,contrast,{name:thing},light=contrast=='past')
    else:
        def repaired(_,ctx,key,cols,detectors=None):
            view=thing(ctx)
            wrap=lambda f: lambda R,C,_: f(*view.rows(R,C),view.ctx)
            return {d:wrap(repairs.DETECTORS[d]) for d in names}
        previous=repairs.repaired
        try:
            repairs.repaired=repaired
            out,at,cols,_=P.score(key,contrast,{d:repairs.DETECTORS[d] for d in names},light=contrast=="past",repair=name)
        finally:
            repairs.repaired=previous
    if out:
        if folder(kind,spec,key,tag)!=rel:
            raise RuntimeError('Method or table changed during scoring. Repeat the run.')
        bench_cache.commit(target,version,names=names,cols=cols,**out,**{f"at|{k}":v for k,v in at.items()})
    return key,contrast,"done" if out else "too short"


def is_new(key):
    return os.path.exists(f"{P.DATA}/{key}.npz")  # else a table of the earlier study


def same_season(x, folder, key):
    """The forward windows without the drifted ones from the earlier half of P3. None if a table is stored without the length of its periods."""
    if not is_new(key):
        return None
    half, y = np.load(f"{P.DATA}/{key}.npz")["lengths"][2] / 2, dict(x)
    for f in (folder, "results_periods"):
        if os.path.exists(path := f"{P.ROOT}/{f}/{key}.forward.npz"):
            z = np.load(path)
            at = {k[3:]: z[k] for k in z.files if k.startswith("at|") and k.endswith("|drift")}
            if at:
                break
    for k in [k for k in x if k.endswith("|drift")]:
        late = at[k] >= half
        if late.any():
            y[k] = x[k][late]
        else:
            y = {q: v for q, v in y.items() if q.split("|")[0] != k.split("|")[0]}
    return y or None


def scores(folder, key, column):
    """Score of one column (a detector, or the average of the 12) in every cell for one table."""
    import repairs_eval as E

    r = {}
    if not is_new(key) and folder.startswith("results_periods"):
        folder = folder.replace("results_periods", "results_periods_dev", 1)
    for contrast in ("forward", "past", "now"):
        f = "results_periods_second_divide" if (folder, contrast) == ("results_periods_divide", "past") else folder
        x = E.read(f, key, contrast)[0] if os.path.exists(f"{P.ROOT}/{f}/{key}.{contrast}.npz") else None
        if x is None:
            continue
        have = [d for d in x[next(iter(x))].columns if not next(v for q, v in x.items() if q.endswith("|drift"))[d].isna().any()]
        s = E.score(x, contrast, have)
        r[contrast] = np.nan if s is None else s.get(column, np.nan)
        if contrast == "forward" and (y := same_season(x, folder, key)):
            r["season"] = E.score(y, contrast, have).get(column, np.nan)
        if contrast == "now":
            r |= {c: v for c in ("ci", "rd", "ri") if np.isfinite(v := E.cells(x, have).get(f"{c}_{column}", np.nan))}
    return r


def large_reference(keys, detector):
    """Scores of a common detector with 1,500 reference rows, from tables/equal_reference.csv; the cells that were not run are empty."""
    t = pd.read_csv(f"{P.ROOT}/tables/equal_reference.csv", index_col="table").reindex(keys)
    return pd.DataFrame({c: t[f"{g}_{detector}"] for c, g in (("forward", "forward"), ("past", "past"), ("ri", "usual")) if f"{g}_{detector}" in t}).reindex(columns=list(CELLS)).astype(float)


def groups(keys):
    """Groups of tables that the standard report shows apart: fixed properties of the tables and how visible the drift is for the 16 common detectors."""
    t = pd.read_csv(f"{P.ROOT}/tables/periods.csv", index_col="table").reindex(keys)  # tables of your own are in no group
    known, level = t.kind.notna(), t[list(repairs.DETECTORS)].astype(float).mean(axis=1)
    every = pd.Series(True, t.index)
    return {"all": every, "drift easy to see": level > 0.6, "drift hard to see": known & ~(level > 0.6), "clock columns": t.clock_columns > 0, "no clock columns": t.clock_columns == 0, "event records": t.kind == "event", "scheduled records": t.kind == "scheduled"}


def report(kind, spec, keys, tag=""):
    from periods_eval import mean_ci

    name = spec.split(":")[1]
    column = name if kind == "detector" else "average12"
    frame = lambda folder, column: pd.DataFrame({k: scores(folder, k, column) for k in keys}).T.reindex(columns=list(CELLS)).astype(float)
    mine = pd.DataFrame({k: scores(folder(kind,spec,k,tag), k, column) for k in keys}).T.reindex(columns=list(CELLS)).astype(float)
    plain = frame("results_periods", "average12")
    rows = {name: mine, "average of 12, no repair": plain, "T2 chart on past blocks": frame("results_periods_history", "T2_summary")}
    rows |= {"random forest, 1500 reference rows": large_reference(keys, "C2ST_RF"), "average of 16, 1500 reference rows": large_reference(keys, "average")}
    if kind == "repair":
        rows["average of 12, divide by D"] = frame("results_periods_divide", "average12")
    show = pd.DataFrame({n: v.mean() for n, v in rows.items()}).T.reindex(columns=list(CELLS)).rename(columns=CELLS)
    print(f"\nAUROC, mean over {len(keys)} tables\n" + show.round(3).T.to_string())
    out = []
    for g, keep in groups(keys).items():
        for n, v in rows.items():
            d = (mine.forward - v.forward)[keep].dropna().astype(float)
            if n != name and len(d) > 1:
                m, lo, hi = mean_ci(d)
                out.append([g, len(d), n, mine.forward[keep].mean(), m, lo, hi, (d > 0).sum(), (d < 0).sum()])
    print(f"\nforward protocol: {name} against the reference results, 95% bootstrap interval over tables")
    print(pd.DataFrame(out, columns="tables n against score difference from to better worse".split()).round(3).to_string(index=False) if out else "needs at least two tables; run without --test or --tables to get it")
    if kind == "repair":
        d = (mine - plain).reindex(columns=list(CELLS)).rename(columns=CELLS)
        print("\nchange through the repair, all cells\n" + pd.DataFrame(dict(mean=d.mean(), se=d.std() / np.sqrt(d.notna().sum()), better=(d > 0).sum(), worse=(d < 0).sum())).round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detector")
    p.add_argument("--repair")
    p.add_argument("--tables", default="all")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--test", action="store_true")
    p.add_argument("--cache-tag", default="", help="Identity of external dependencies or fitted weights")
    p.add_argument("--refresh", action="store_true", help="Ignore an existing custom result")
    p.add_argument("--build", help="module with loaders of your own tables")
    a = p.parse_args()
    listed = open(f"{P.ROOT}/notes/registered_tables.txt", encoding="utf-8").read().split()
    earlier = sorted(f[:-4] for f in os.listdir(P.OLD) if f.endswith(".npz")) if a.tables == "development" else []
    keys = listed if a.tables == "all" else earlier or a.tables.split(",")
    todo = [(k, s) for k, s in (("detector", a.detector), ("repair", a.repair)) if s]
    if a.test:
        keys, todo = listed[:1], [("detector", "bench:largest_mean_gap"), ("repair", "bench:HalfOfTheColumns")]
    if a.build:
        old = set(P.load_sources())
        importlib.import_module(a.build)
        for k in [k for k in P.T if k not in old]:
            print(k, "rows and columns:", P.build(k), "long enough:", P.eligible(k)[0], flush=True)
        sys.exit()
    if not todo:
        sys.exit(__doc__)
    for kind, spec in todo:
        jobs = [(kind, spec, k, c, a.cache_tag, a.refresh) for k in keys for c in ("forward", "past", "now") if c != "past" or is_new(k)]
        if a.jobs > 1:
            with ProcessPoolExecutor(a.jobs) as pool:
                for r in pool.map(work, jobs):
                    print(*r, flush=True)
        else:
            for j in jobs:
                print(*work(j), flush=True)
        report(kind, spec, keys, a.cache_tag)
