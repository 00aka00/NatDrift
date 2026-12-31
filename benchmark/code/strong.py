"""Compare history detectors with the strongest common detectors.

    python strong.py    -> tables/strong.json

Differences in mean AUROC, history detectors minus common ones, with 95% intervals over the 67 tables and the event tables
(event_*: small reference sample; event_equal_*: no clock columns, 1,500 reference rows):
    mean    mean of the 7 minus mean of the 16
    median  median of the 7 minus median of the 16
    best    mean of the 7 minus mean of the 7 common detectors with the highest mean AUROC in the same setting
"""

import json

from fair import EVERY, HIST, ROOT, STANDARD, mean_ci, pd

if __name__ == "__main__":
    read = lambda f: pd.read_csv(f"{ROOT}/tables/{f}.csv", index_col="table")
    s, U, E, N = [read(f) for f in ("periods", "usual_scores", "equal_reference", "no_clock")]
    part = lambda T, g: T.loc[s.index, [f"{g}_{d}" for d in EVERY]].set_axis(EVERY, axis=1).astype(float)
    settings = dict(small_forward=part(s, "forward"), large_forward=part(E, "forward"), large_past=part(E, "past"), noclock_forward=part(N, "forward"), noclock_past=part(N, "past"))
    settings |= dict(small_usual=U.loc[s.index, EVERY].astype(float), large_usual=part(E, "usual"), noclock_usual=part(N, "usual"))
    V = read("events")
    settings |= {f"event_{n}": V.reindex(columns=[f"{g}_{d}" for d in EVERY]).set_axis(EVERY, axis=1).astype(float) for n, g in (("forward", "forward"), ("equal_forward", "forward_large"), ("equal_past", "past_large"), ("usual", "usual"))}
    settings["event_equal_excess"] = settings["event_equal_forward"] - settings["event_equal_past"]  # change - step without it
    R = {}
    for k, A in settings.items():
        H, C = A[HIST], A[STANDARD]
        top = list(C.mean().sort_values(ascending=False).index[: len(HIST)])
        for name, v in dict(mean=H.mean(axis=1) - C.mean(axis=1), median=H.median(axis=1) - C.median(axis=1), best=H.mean(axis=1) - C[top].mean(axis=1)).items():
            R[f"{k}|{name}"] = [*map(float, mean_ci(v.dropna())), len(v)]
        R[f"{k}|history"], R[f"{k}|common"] = [[*map(float, mean_ci(X.mean(axis=1))), len(X)] for X in (H, C)]
        R[f"{k}|order"] = list(A.mean().sort_values(ascending=False).index)
    json.dump(R, open(f"{ROOT}/tables/strong.json", "w"), indent=1)
    for k, v in R.items():
        print(k, [round(x, 3) for x in v] if k.split("|")[1] != "order" else v[:7])
