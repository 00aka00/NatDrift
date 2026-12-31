"""Detector scores on tables with three periods and windows of consecutive records.

    python periods.py build <table,...|all>        download and prepare                    -> data/periods/<table>.npz and .json
    python periods.py list                         tables, sizes, eligibility
    python periods.py run <table,...|all>          the 16 two-sample detectors             -> results_periods/
    python periods.py run all --history            the detectors of history.py             -> results_periods_history/
    python periods.py run all --repair rule        the 16 detectors behind a repair        -> results_periods_rule/
    python periods.py run development [--history]  the 32 development tables (two periods) -> results_periods_dev/
    python periods.py run all --detector module:function[,...]    other detectors          -> results_custom/periods/<names>/

Tables are defined in sources_*.py. Each has three periods P1 < P2 < P3 with rows in time order.

    now      P2 is the reference and P3 the current period.
    past     P1 is the reference and P2 the current period.
    forward  as `now`, with fitting and calibration on the first half of P2 and clean test windows from the second half.
    random   as `now`, with windows of randomly drawn rows.

The reference period is cut into chunks of 600 rows. A random quarter of the chunks is used to fit detectors, the others give the windows.
Clean windows are disjoint blocks of n consecutive rows, at most 60 from the early and 60 from the late half of the reference period, with
one chunk left out in between. Scales, weights and choices learned from the clean windows of one half are applied to the other half.
Drifted windows are at most 80 disjoint blocks of the current period. Every window has its own random seed.
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
import zlib

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from target_masks import binary, has_classes

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW, DATA, OUT = f"{ROOT}/data/raw_periods/{os.getpid()}", f"{ROOT}/data/periods", f"{ROOT}/results_periods"
OLD = f"{ROOT}/data/stream"
SIZES, CHUNK, MAX_ROWS = (50, 100, 300), 600, 48000
N_CLEAN, N_DRIFTED, N_INJECTED, MIN_BLOCKS = 60, 80, 6, 20  # clean and injected windows: per half
RANDOM_SIZES, SHARES, N_RANDOM_CLEAN, N_RANDOM, N_RANDOM_INJECTED = (100, 300), (0.1, 0.2, 0.4, 1.0), 60, 20, 3
NOT_DIVIDED = ("IForest", "BBSD", "C2ST_RF", "C2ST_GBDT")  # the design effect cannot be divided out of these four, so repairs are compared on the other 12
FOUR_CELLS = ("divide", "shuffled", "rule", "names")  # repairs run with consecutive and random windows, dated and injected drift; the others: forward and usual protocol
AREAS = ("city", "environment", "archives", "world", "federal")
T = {}


# definitions used by sources_*.py
def table(domain, name, publisher, page, licence, licence_url, same_season, note=""):
    """Register a function that returns [P1, P2, P3], [columns to drop], label column or None. Rows must be in time order.
    A column named _seg marks unbroken stretches: windows never cross a change of its value."""

    def deco(f):
        T[f.__name__] = (f, dict(domain=domain, name=name, publisher=publisher, page=page, licence=licence, licence_url=licence_url, same_season=same_season, note=note))  # fmt: skip
        return f

    return deco


def fetch(url, suffix="", first_bytes=None):
    """Download one public file to a temporary folder (deleted after the table has been built) and note size and checksum."""
    import hashlib

    os.makedirs(RAW, exist_ok=True)
    if shutil.disk_usage(ROOT).free < 1.2e9:
        raise SystemExit("less than 1.2 GB of free disk: stopped")
    path = f"{RAW}/{zlib.crc32(url.encode()):08x}{suffix}"
    cmd = ["curl", "-q", "--proto", "=https", "--proto-redir", "=https", "-sSL", "--fail", "--compressed", "--retry", "4", "--retry-delay", "5", "-m", "1500", "-A", "Mozilla/5.0", "-o", path]
    if first_bytes:
        cmd += ["-r", f"0-{first_bytes - 1}"]
    if not os.path.exists(path):
        subprocess.run([*cmd, "--", url], check=True)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    fetch.log.append(dict(url=url, bytes=os.path.getsize(path), sha256=h, date=time.strftime("%Y-%m-%d")))
    return path


fetch.log = []


def socrata(base, select, where, order, limit=60000):
    """One query to a Socrata portal, e.g. base = "https://data.ny.gov/resource/3x8r-34rs"."""
    from urllib.parse import quote

    q = lambda s: quote(s, safe="(),:'*")
    url = f"{base}.csv?$select={q(select)}&$where={q(where)}&$order={q(order)}&$limit={limit}"
    return pd.read_csv(fetch(url, ".csv"), low_memory=False)


# build
class Slot:
    """At most two tables are built at the same time, to spare memory and disk."""

    def __enter__(self):
        os.makedirs(f"{ROOT}/data", exist_ok=True)
        while True:
            for i in (0, 1):
                self.path = f"{ROOT}/data/build_slot_{i}.lock"
                if os.path.exists(self.path) and time.time() - os.path.getmtime(self.path) > 2400:
                    os.remove(self.path)  # left behind by a killed process
                try:
                    return os.close(os.open(self.path, os.O_CREAT | os.O_EXCL))
                except (FileExistsError, PermissionError):
                    pass
            time.sleep(5)

    def __exit__(self, *_):
        os.remove(self.path)


def build(key):
    f, info = T[key]
    fetch.log = []
    P, drop, label = f()
    P = [p.iloc[:MAX_ROWS].reset_index(drop=True) for p in P]
    seg = [p["_seg"].values if "_seg" in p else np.zeros(len(p), int) for p in P]
    cols = [c for c in P[0].columns if all(c in p.columns for p in P) and c not in drop and c not in ("_seg", label)]
    z, kinds = dict(lengths=[len(p) for p in P], seg=np.concatenate(seg).astype(np.int32)), {}
    for i, c in enumerate(cols + ([label] if label else [])):
        s = pd.concat([p[c] for p in P], ignore_index=True)
        num = pd.to_numeric(s, errors="coerce")
        parts = np.repeat(np.arange(3), z["lengths"])
        # a column is numeric when nearly every recorded value is a number in every period
        numeric = not pd.api.types.is_bool_dtype(s) and all((num.notna() | s.isna())[parts == k].mean() > 0.99 for k in range(3))
        if numeric:
            v = num.astype(float).values
        else:
            v = s.astype(str).where(s.notna()).pipe(lambda x: pd.factorize(x)[0]).astype(float)
            v[v < 0] = np.nan
        for t in (np.float32, np.float64):  # smallest type that keeps every value
            if np.array_equal(v.astype(t).astype(float), v, equal_nan=True):
                v = v.astype(t)
                break
        z["y" if c == label and i == len(cols) else f"x{i}"] = v
        kinds[c] = bool(numeric)
    os.makedirs(DATA, exist_ok=True)
    np.savez_compressed(f"{DATA}/{key}.npz", cols=np.array(cols, str), numeric=np.array([kinds[c] for c in cols]), y_numeric=bool(label and kinds[label]), **z)
    record = dict(info, area=f.__module__.replace("sources_", ""), rows=[int(n) for n in z["lengths"]], columns=len(cols), files=fetch.log)
    json.dump(record, open(f"{DATA}/{key}.json", "w"), indent=1)
    shutil.rmtree(RAW, ignore_errors=True)
    return z["lengths"], cols


def contrast(key, ref, cur):
    """Encoded reference and current period with the same column rules as the earlier tasks (prep.py), seen from the reference period."""
    from scipy.stats import ks_2samp

    if not os.path.exists(f"{DATA}/{key}.npz"):  # an earlier table, already encoded, with two periods
        z = np.load(f"{OLD}/{key}.npz")
        m = slice(0, MAX_ROWS)
        return z["XA"][m], z["XB"][m], z["yA"][m], z["cat"], [str(c) for c in z["cols"]], z["segA"][m], z["segB"][m], {}
    z = np.load(f"{DATA}/{key}.npz")
    end = np.cumsum(z["lengths"])
    part = lambda v, k: v[end[k] - z["lengths"][k] : end[k]]
    A, B, cat, keep, dropped = [], [], [], [], {}
    for i, c in enumerate(z["cols"]):
        v = z[f"x{i}"].astype(float)
        a, b = part(v, ref), part(v, cur)
        if min(np.isfinite(a).mean(), np.isfinite(b).mean()) < 0.5:
            dropped[str(c)] = "not recorded"
            continue
        a, b = [np.where(np.isfinite(x), x, np.nan) for x in (a, b)]
        k = not (z["numeric"][i] and len(np.unique(a[~np.isnan(a)])) > 12)
        if k:  # the 20 most frequent reference values, everything else shares one code; missing is a value of its own
            a, b = [np.where(np.isnan(x), -9.0e15, x) for x in (a, b)]
            u, n = np.unique(a, return_counts=True)
            code = {x: j for j, x in enumerate(u[np.argsort(-n, kind="stable")][:20])}
            a, b = [pd.Series(x).map(code).fillna(len(code)).values.astype(float) for x in (a, b)]
        if len(np.unique(a[~np.isnan(a)])) < 2:
            dropped[str(c)] = "constant in the reference period"
            continue
        if k:
            p, q = [np.bincount(x.astype(int), minlength=25) / len(x) for x in (a, b)]
            gap = 0.5 * np.abs(p - q).sum()
        else:
            gap = ks_2samp(a[~np.isnan(a)], b[~np.isnan(b)]).statistic
        if gap >= 0.95:
            dropped[str(c)] = "recording change"
            continue
        A.append(a), B.append(b), cat.append(k), keep.append(str(c))
    # The target uses the full reference period.
    # See strict_run.py for chronological fitting.
    y = np.full(len(A[0]), np.nan)
    if "y" in z.files:
        v = part(z["y"].astype(float), ref)
        y = binary(v, v, z["y_numeric"])
    return np.column_stack(A), np.column_stack(B), y, np.array(cat), keep, part(z["seg"], ref), part(z["seg"], cur), dropped


# windows
def blocks(seg, chunks, n):
    """First rows of the disjoint blocks of n rows inside the given chunks that do not cross a gap in time."""
    s = (np.asarray(chunks)[:, None] * CHUNK + np.arange(0, CHUNK - n + 1, n)[None]).ravel()
    s = s[s + n <= len(seg)]
    broken = np.r_[0, np.cumsum(np.diff(seg) != 0)]
    return s[broken[s] == broken[s + n - 1]]


def layout(key, name, segA, segB):
    """Chunks for fitting, early and late clean chunks, and the blocks that are used for every window size."""
    rng = np.random.default_rng(zlib.crc32(f"periods|{key}|{name}".encode()))
    chunks = np.arange(len(segA) // CHUNK)
    if name == "forward":  # fit and calibrate on the first half, judge on the second
        early = chunks[: len(chunks) // 2]
        fit = np.sort(rng.choice(early, max(1, len(early) // 2), replace=False))
        free = np.setdiff1d(early, fit)
        halves = free, chunks[len(early) + 1 :]
    else:
        fit = np.sort(rng.choice(chunks, max(1, round(len(chunks) / 4)), replace=False))
        free = np.setdiff1d(chunks, fit)
        h = len(free) // 2
        halves = free[:h], free[h + 1 :]
    out = {}
    for n in SIZES:
        clean = [blocks(segA, c, n) for c in halves]
        drifted = blocks(segB, np.arange(len(segB) // CHUNK), n)
        if min(map(len, clean)) < (MIN_BLOCKS if name != "forward" else MIN_BLOCKS // 2) or len(drifted) < MIN_BLOCKS:
            continue
        pick = lambda s, m: np.sort(rng.choice(s, min(m, len(s)), replace=False))
        out[n] = [pick(c, N_CLEAN) for c in clean], pick(drifted, N_DRIFTED)
    return fit, free, halves, out


def score(key, name, custom=None, families=("EDIT",), light=None, repair=None):
    """Statistics of all detectors on every window of one contrast. `at` gives the first row of every clean and drifted block.
    light: no injected windows; "usual": nothing but the usual protocol (random windows, injected drift)."""
    from detectors import DETECTORS, Context
    from history import expected_gain
    from injections import EDIT, ROWS, draw_edit, draw_rows
    from sklearn.cluster import KMeans

    A, B, y, cat, cols, segA, segB, _ = contrast(key, *dict(now=(1, 2), forward=(1, 2), past=(0, 1))[name])
    fit, free, halves, plan = layout(key, name, segA, segB)
    rows_of = lambda chunks: (np.asarray(chunks)[:, None] * CHUNK + np.arange(CHUNK)[None]).ravel()
    seed = lambda *a: np.random.default_rng(zlib.crc32("|".join(map(str, ("periods", key, name, *a))).encode()))
    pool = rows_of(fit)
    pool = np.sort(seed("fit").choice(pool, min(1500, len(pool)), replace=False))
    has_labels = has_classes(y[pool])
    ctx = Context(A[pool], cat, y[pool] if has_labels else None)
    ctx.centres = [KMeans(c, n_init=2, random_state=c).fit(ctx.enc(A[pool])).cluster_centers_ for c in (4, 6, 8, 12)]
    A, B, usable = ctx.fill(A), ctx.fill(B), rows_of(free)
    ctx.past = A[rows_of(fit)].reshape(len(fit), CHUNK, -1)  # clean chunks in time order, for detectors that use a history
    ctx.pool, ctx.pool_y = A[pool], y[pool] if has_labels else None
    names = custom or DETECTORS
    if repair:
        from repairs import repaired

        names = repaired(repair, ctx, key, cols, names)
        if names is None:
            return None, None, cols, np.nan
    light = bool(custom) if light is None else light  # a detector under test needs no injected windows
    out, at = {}, {}

    def compare(cond, R, C):
        while True:
            try:
                s = [np.nan if d == "BBSD" and not has_labels else f(R, C, ctx) for d, f in names.items()]
                break
            except MemoryError:  # wait for free memory
                time.sleep(30)
        out.setdefault(cond, []).append(s)

    def reference(r, n, lo=None):
        far = usable if lo is None else usable[(usable < lo - n) | (usable >= lo + 2 * n)]
        return A[r.choice(far, n, replace=False)]

    for n, (clean, drifted) in plan.items():
        if light == "usual":
            break
        for h, starts in enumerate(clean):
            for i, s in enumerate(starts):
                compare(f"{n}|clean{h}", reference(seed(n, "clean", h, i), n, s), A[s : s + n])
            at[f"{n}|clean{h}"] = starts
        for i, s in enumerate(drifted):
            compare(f"{n}|drift", reference(seed(n, "drift", i), n), B[s : s + n])
        at[f"{n}|drift"] = drifted
        if light or name != "now":
            continue
        for family in families:
            wide = CHUNK if n == 300 else 4 * n
            for g, f in dict(EDIT=EDIT, ROWS=ROWS)[family].items():
                for h, chunks in enumerate(halves):
                    first = blocks(segA, chunks, n if family == "EDIT" else wide)
                    for sev in range(3):
                        for i in range(N_INJECTED if len(first) else 0):
                            r = seed(n, g, sev, h, i)
                            s = r.choice(first)
                            m = n if family == "EDIT" else wide
                            if g == "label" and not has_classes(y[s : s + m]):
                                continue
                            C = (draw_edit if family == "EDIT" else draw_rows)(f, A[s : s + m], y[s : s + m], ctx, sev, n, r)
                            compare(f"{n}|{g}:{sev}:{h}", reference(r, n, s), C)
    if name == "now":
        for n in RANDOM_SIZES:
            if n not in plan:
                continue
            for i in range(2 * N_RANDOM_CLEAN):
                q = seed(n, "random clean", i).choice(usable, 2 * n, replace=False)
                compare(f"{n}|random|clean", A[q[:n]], A[q[n:]])
            for k, share in enumerate(() if light == "usual" else SHARES):
                for i in range(N_RANDOM):
                    r = seed(n, "random drift", k, i)
                    q, m = r.choice(usable, 2 * n, replace=False), max(1, round(share * n))
                    compare(f"{n}|random|drift:{k}", A[q[:n]], np.vstack([A[q[n : 2 * n - m]], B[r.choice(len(B), m, replace=False)]]))
            if light is True or "EDIT" not in families:
                continue
            for g, f in EDIT.items():
                for sev in range(3):
                    for i in range(N_RANDOM_INJECTED):
                        r = seed(n, "random", g, sev, i)
                        q = r.choice(usable, 2 * n, replace=False)
                        compare(f"{n}|random|{g}:{sev}", A[q[:n]], f(A[q[n:]], ctx, sev, r))
    return {k: np.array(v, np.float32) for k, v in out.items()}, at, cols, expected_gain(ctx)


def eligible(key):
    """Decided from row counts before any detector runs: both contrasts must allow windows of 50 and of 100 rows."""
    z = np.load(f"{DATA}/{key}.npz")
    end = np.cumsum(z["lengths"])
    seg = [z["seg"][e - m : e] for e, m in zip(end, z["lengths"])]
    sizes = {name: list(layout(key, name, seg[a], seg[b])[3]) for name, a, b in (("past", 0, 1), ("now", 1, 2))}
    return min(len(set(s) & {50, 100}) for s in sizes.values()) == 2, sizes


def run(keys, custom=None, families=("EDIT",), contrasts=("now", "past", "forward"), folder=OUT, history=False, repair=None):
    from history import CONTROLS, HISTORY

    if repair:
        from repairs import ALL16

        folder, contrasts = f"{folder}_{repair}", [c for c in contrasts if c != "past"]
    names, folder = (HISTORY | CONTROLS, f"{folder}_history") if history else (custom, folder)
    if custom:
        folder = f"{ROOT}/results_custom/periods/{'+'.join(custom)}"
    if families == ("ROWS",):
        folder = f"{folder}_rows"
    os.makedirs(folder, exist_ok=True)
    for key in keys:
        for name in contrasts:
            target, lock = f"{folder}/{key}.{name}.npz", f"{folder}/{key}.{name}.lock"
            if os.path.exists(target) and not custom:
                continue
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except (FileExistsError, PermissionError):
                continue
            t0 = time.time()
            try:
                from detectors import DETECTORS

                light = bool(custom)
                if repair and not history:
                    light = name == "now" and repair not in FOUR_CELLS and "usual"
                    names = {d: f for d, f in DETECTORS.items() if d not in NOT_DIVIDED or (name == "forward" and repair in ALL16)}
                out, at, cols, gain = score(key, name, names, families, light=light, repair=repair)
                if out is None:  # the repair changes nothing on this table
                    np.savez_compressed(target, names=[], cols=cols, unchanged=True)
                    continue
                if not out:
                    print(key, name, "too short", flush=True)
                    continue
                np.savez_compressed(target, names=list(names or DETECTORS), cols=cols, expected_gain=gain, **out, **{f"at|{k}": v for k, v in at.items()})
                print(key, name, f"{time.time() - t0:.0f}s", flush=True)
            except Exception as e:
                print("!!", key, name, type(e).__name__, str(e)[:200], flush=True)
            finally:
                os.remove(lock)


def load_sources():
    for a in AREAS:
        if os.path.exists(f"{ROOT}/code/sources_{a}.py"):
            importlib.import_module(f"sources_{a}")
    return T


if __name__ == "__main__":
    sys.modules["periods"] = sys.modules["__main__"]  # sources_*.py import this module
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["build", "list", "run"])
    p.add_argument("tables", nargs="?", default="all")
    p.add_argument("--detector", help="module:function, several separated by commas (run only)")
    p.add_argument("--rows", action="store_true", help="injections that re-draw real rows instead of cell edits")
    p.add_argument("--history", action="store_true", help="the detectors of history.py instead of the 16")
    p.add_argument("--repair", help="one of the repairs in repairs.py, or several separated by commas, before every detector")
    a = p.parse_args()
    built = sorted(f[:-4] for f in os.listdir(DATA) if f.endswith(".npz")) if os.path.isdir(DATA) else []
    if a.command == "build":
        load_sources()
        for k in [k for k in T if k not in built] if a.tables == "all" else a.tables.split(","):
            try:
                with Slot():
                    n, cols = build(k)
                print(f"{k:32s} rows {n} columns {len(cols)}", flush=True)
            except Exception as e:
                print("!!", k, type(e).__name__, str(e)[:300], flush=True)
    keys = built if a.tables == "all" else a.tables.split(",")
    if a.command == "list":
        for k in keys:
            ok, sizes = eligible(k)
            print(f"{k:32s} {'eligible' if ok else 'TOO SHORT':10s} {sizes}")
    if a.command == "run":
        from run import load_function

        custom = dict(load_function(s) for s in a.detector.split(",")) if a.detector else None
        dev = a.tables == "development"
        keys = sorted(f[:-4] for f in os.listdir(OLD) if f.endswith(".npz")) if dev else [k for k in keys if eligible(k)[0]]
        for repair in a.repair.split(",") if a.repair else [None]:
            if dev:
                run(keys, custom, contrasts=("now", "forward"), folder=f"{ROOT}/results_periods_dev", history=a.history, repair=repair)
            else:
                run(keys, custom, ("ROWS",) if a.rows else ("EDIT",), history=a.history, repair=repair)
