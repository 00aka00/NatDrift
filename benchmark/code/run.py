"""Score detectors on natural and injected drift (two-period tasks, random windows).

    python run.py bike,wine                           16 detectors on the main tasks       -> results/
    python run.py avocado --set fresh                 the fresh tasks                      -> results_fresh/
    python run.py core --detector module:function     all hosted tasks, main and fresh     -> results_custom/{main,fresh}/
    python run.py bike --large                        windows of 1000 rows                 -> results_large/
    python run.py bike --detector module:function     another detector                     -> results_custom/<set>/<function>/
    python run.py bike --injection module:function    another generator                    -> results_injection/<set>/<function>/

Existing results are kept unless --force is given. Several processes can share a task list.

For each window size n the statistic of every detector is saved for
    null      a window from A against a window from A
    natural   a window from A against a window with a share eta of rows from B
    <inj>:s   a window from A against an injected window of A, severity s
Windows depend only on the task name.
"""

import argparse
import json
import importlib
import os
import sys
import time
import warnings
import zlib

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import numpy as np

from detectors import Context, DETECTORS
from injections import EDIT, ROWS, SNAP, draw_edit, draw_rows

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = dict(main="tasks", fresh="fresh")
STANDARD = dict(sizes=(100, 300), null=100, natural=40, injected=10, eta=(0.1, 0.2, 0.4, 1.0))
LARGE = dict(sizes=(1000,), null=60, natural=20, injected=4, eta=(0.03, 0.06, 0.12, 0.25))


def onset(A, B, n, share, rng):
    """n rows of which a share comes from domain B."""
    k = max(1, int(round(share * n)))
    return np.vstack([A[: n - k], B[rng.choice(len(B), k, replace=False)]])


def builtin_conditions(cfg, has_labels):
    """(name, generator, sampler, severity) in the fixed order in which windows are drawn."""
    conds = [("null", None, None, 0)] * cfg["null"]
    conds += [(f"natural:{s}", None, None, s) for s in range(len(cfg["eta"])) for _ in range(cfg["natural"])]
    for family, sampler in ((EDIT, draw_edit), (SNAP, draw_edit), (ROWS, draw_rows)):
        for name, f in family.items():
            if name == "label" and not has_labels:
                continue
            conds += [(f"{name}:{s}", f, sampler, s) for s in range(3) for _ in range(cfg["injected"])]
    return conds


def prepare(task, which):
    """Load a task and fit everything detectors may learn on reference rows that never enter a window."""
    from sklearn.cluster import KMeans

    z = np.load(f"{ROOT}/data/{DATA[which]}/{task}.npz", allow_pickle=False)
    XA, yA, XB, cat = z["XA"], z["yA"], z["XB"], z["cat"]
    rng = np.random.default_rng(zlib.crc32(task.encode()))
    order = rng.permutation(len(XA))
    k = min(1500, len(XA) // 3)
    fit, pool = order[:k], order[k:]
    has_labels = len(np.unique(yA)) > 1
    ctx = Context(XA[fit], cat, yA[fit] if has_labels else None)
    P, y, B = ctx.fill(XA[pool]), yA[pool], ctx.fill(XB)
    ctx.support = [np.unique(P[:, j]) for j in range(P.shape[1])]
    ctx.centres = [KMeans(c, n_init=2, random_state=c).fit(ctx.enc(XA[fit])).cluster_centers_ for c in (4, 6, 8, 12)]
    return P, y, B, ctx, has_labels, rng


def score(task, which, cfg, detectors, injection=None, natural_only=False):
    """Raw statistics {"n|condition": draws x detectors}. injection = (name, function) replaces the built-in generators."""
    P, y, B, ctx, has_labels, rng = prepare(task, which)
    out = {}
    for n in cfg["sizes"]:
        if len(P) < 3 * n or len(B) < n:
            continue
        stats = {}

        def add(cond, R, C):
            values = [np.nan if d == "BBSD" and not has_labels else f(R, C, ctx) for d, f in detectors.items()]
            stats.setdefault(cond, []).append(values)

        for cond, f, sampler, s in builtin_conditions(cfg, has_labels):
            q = rng.permutation(len(P))
            R, rest = P[q[:n]], q[n:]
            if cond == "null":
                C = P[rest[:n]]
            elif cond.startswith("natural"):
                C = onset(P[rest], B, n, cfg["eta"][s], rng)
            else:  # drawn even when it is not scored, so that later windows stay the same
                C = sampler(f, P[rest], y[rest], ctx, s, n, rng)
                if injection or natural_only:
                    continue
            add(cond, R, C)
        if injection:
            name, f = injection
            own = np.random.default_rng(zlib.crc32(f"{task}|{n}|{name}".encode()))
            for s in range(3):
                for _ in range(cfg["injected"]):
                    q = own.permutation(len(P))
                    add(f"{name}:{s}", P[q[:n]], f(P[q[n:]], y[q[n:]], ctx, s, n, own))
        out.update({f"{n}|{c}": np.array(v, np.float32) for c, v in stats.items()})
    return out


def load_function(spec):
    module, name = spec.split(":")
    sys.path.insert(0, os.getcwd())
    return name, getattr(importlib.import_module(module), name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tasks", help="comma-separated task names, 'all', or 'core' (the 36 tasks whose arrays are hosted, from both sets)")
    p.add_argument("--set", choices=list(DATA), help="main (default) or fresh; 'core' without --set covers both")
    p.add_argument("--large", action="store_true")
    p.add_argument("--detector", help="module:function, several separated by commas")
    p.add_argument("--injection", help="module:function")
    p.add_argument("--natural-only", action="store_true", help="skip the injected windows")
    p.add_argument("--force", action="store_true", help="recompute built-in results")
    p.add_argument("--resume", action="store_true", help="custom runs: keep tasks that are already done")
    p.add_argument("--quick", action="store_true", help="few draws, for testing")
    a = p.parse_args()
    if a.detector and a.injection:
        p.error("use --detector or --injection, not both")
    sets = [a.set] if a.set else ["main", "fresh"] if a.tasks == "core" and not a.large else ["main"]
    for a.set in sets:
        run_set(a, p)


def run_set(a, p):
    if a.large and (a.detector or a.injection or a.set == "fresh"):
        p.error("--large is only available for the built-in run on main tasks")
    cfg = dict(LARGE if a.large else STANDARD)
    if a.quick:
        cfg.update(null=6, natural=3, injected=1)
    detectors, injection = DETECTORS, None
    folder = "results_large" if a.large else dict(main="results", fresh="results_fresh")[a.set]
    if a.detector:
        detectors = dict(load_function(s) for s in a.detector.split(","))
        folder = f"results_custom/{a.set}/{'+'.join(detectors)}"
    if a.injection:
        injection = load_function(a.injection)
        folder = f"results_injection/{a.set}/{injection[0]}"
    if a.quick:
        folder = f"results_quick/{folder}"
    folder = f"{ROOT}/{folder}"
    os.makedirs(folder, exist_ok=True)
    tasks = a.tasks.split(",")
    if a.tasks in ("all", "core"):
        tasks = sorted(f[:-4] for f in os.listdir(f"{ROOT}/data/{DATA[a.set]}"))
    if a.tasks == "core":
        tasks = [t for t in tasks if t in json.load(open(f"{ROOT}/redistributable.json"))]
    keep_existing = not (a.injection or a.force or a.quick or a.detector) or a.resume
    for task in tasks:
        target, lock = f"{folder}/{task}.npz", f"{folder}/{task}.lock"
        if keep_existing and os.path.exists(target):
            print(task, "exists, skipped", flush=True)
            continue
        if os.path.exists(lock) and time.time() - os.path.getmtime(lock) > 4 * 3600:
            os.remove(lock)  # left behind by a killed worker
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except (FileExistsError, PermissionError):
            print(task, "is being computed by another worker, skipped", flush=True)
            continue
        try:
            t0 = time.time()
            res = score(task, a.set, cfg, detectors, injection, a.natural_only)
            np.savez_compressed(target, names=list(detectors), **res)
            print(task, f"{time.time() - t0:.0f}s", flush=True)
        finally:
            os.remove(lock)


if __name__ == "__main__":
    main()
