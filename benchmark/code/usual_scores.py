"""AUROC of all detectors in the usual protocol.

    python usual_scores.py    -> tables/usual_scores.csv

One row per table. For history detectors, `calm|<detector>` is the share of clean random windows whose statistic lies below the median over
clean consecutive windows of the same length.
"""

import numpy as np
import pandas as pd
from history import HISTORY
from periods_eval import EDIT, ROOT, guide, load

if __name__ == "__main__":
    rows = {}
    for key in open(f"{ROOT}/notes/registered_tables.txt", encoding="utf-8").read().split():
        names, x = load("results_periods", key, "now")
        rs = [n for n in (100, 300) if f"{n}|random|clean" in x]
        score = guide({g: [(x[f"{n}|random|clean"], x[f"{n}|random|{g}:{s}"]) for n in rs for s in range(3)] for g in EDIT})
        calm = np.mean([(x[f"{n}|random|clean"] < np.median(np.vstack([x[f"{n}|clean0"], x[f"{n}|clean1"]]), axis=0)).mean(0) for n in rs], axis=0)
        rows[key] = dict(zip(names, score)) | {f"calm|{q}": calm[names.index(q)] for q in HISTORY}
    T = pd.DataFrame(rows).T
    T.to_csv(f"{ROOT}/tables/usual_scores.csv", index_label="table")
    print(T.mean().round(3).to_string())
