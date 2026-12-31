"""Figures from tables/periods*.csv|json and tables/repairs*.csv.

    python figures_periods.py [development]    -> tex/fig/
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from history import HISTORY
from periods_eval import ROOT, mean_ci

BLUE, ORANGE, INK, SUB, GRID, ZERO = "#257de0", "#f47230", "#191919", "#666666", "#ececec", "#9a9a9a"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Linux Libertine O", "Libertinus Serif", "Times New Roman"],
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b5b5b5",
        "axes.linewidth": 0.6,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)
A = "average12"
plt.rcParams.update({"mathtext.fontset": "stix", "xtick.labelsize": 7, "ytick.labelsize": 7})
SAY = dict(
    divide="divide by $D$", rule="drop restless columns", half="divide by $\\sqrt{D}$", twice="divide by $D^2$", shuffled="divide by $D$ of shuffled rows", names="drop clock columns by name",
    time="drop columns tied to time", random="drop columns at random", matched="match reference on clock", large="1,500 reference rows", block="past block as reference",
    lowpc="components of small variance", stable="stable combinations",
)  # fmt: skip
LABEL = dict(
    KS_min="KS min", KS_Fisher="KS Fisher", JS_max="JS", MeanShift="Mean shift", CorrShift="Correlation", PCA_rec="PCA error", IForest="Isol. forest",
    C2ST_LR="C2ST-LR", C2ST_RF="C2ST-RF", C2ST_GBDT="C2ST-GBDT",
    T2_summary="$T^2$ chart", T2_blocks="$T^2$, means", Z_blocks="squared $z$, blocks", kNN_blocks="nearest blocks", KS_blocks="KS, blocks", MMD_blocks="MMD, blocks", W1_blocks="Wasserstein, blocks",
)  # fmt: skip


def change(T, contrast, repair, q):
    """Change of the score q by a repair, one value per table."""
    a, b = T.loc[(contrast, repair), q], T.loc[(contrast, "none"), q]
    return (a - b).dropna().astype(float)


def cells(T, out, ordered=None):
    """The four combinations of windows and drift: the kind of window decides the sign. ordered: the same for learning from past blocks (yardsticks.py)."""
    names = (A, f"ci_{A}", f"rd_{A}", f"ri_{A}")
    of = lambda rep: {q: change(T, "now", rep, q) for q in names}
    panels = [("divide by\ndesign effect", of("divide")), ("drop restless\ncolumns", of("rule"))]
    if ordered is not None:
        panels.append(("learn from blocks,\nnot shuffled rows", {q: ordered[g].dropna() for q, g in zip(names, ("consecutive", "injected", "random", "usual"))}))
    f, ax = plt.subplots(1, len(panels), figsize=(3.35, 1.7), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, (title, v) in zip(ax, panels):
        a.axhline(0, color=ZERO, lw=0.7, zorder=1)
        for k, (color, random, consecutive) in enumerate(((ORANGE, f"rd_{A}", A), (BLUE, f"ri_{A}", f"ci_{A}"))):
            m = np.array([mean_ci(v[q]) for q in (random, consecutive)])
            x = np.array([0, 1]) + (k - 0.5) * 0.09
            a.plot(x, m[:, 0], color=color, lw=1.6, zorder=3, solid_capstyle="round")
            a.vlines(x, m[:, 1], m[:, 2], color=color, lw=1.0, zorder=2)
            a.scatter(x, m[:, 0], s=20, color=color, edgecolor="white", lw=0.7, zorder=4)
        a.set_xticks([0, 1], ["random\nrows", "consec.\nrecords"], fontsize=6.6)
        a.set_xlim(-0.45, 1.45)
        a.set_title(title, fontsize=7, pad=3)
        a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax[0].set_ylabel("change in AUROC", fontsize=7)
    for a in ax[1:]:
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)
    line = lambda c: Line2D([], [], color=c, lw=1.6, marker="o", ms=4)
    f.legend([line(ORANGE), line(BLUE)], ["dated drift", "injected drift"], loc="lower center", bbox_to_anchor=(0.53, 1.05), ncol=2, frameon=False, fontsize=7, handlelength=1.6)
    f.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


def repairs(T, out):
    """Every repair twice: what it does for monitoring, and what the usual protocol says about it."""
    v = {r: (mean_ci(change(T, "forward", r, A)), mean_ci(change(T, "now", r, f"ri_{A}"))) for r in SAY if ("forward", r) in T.index.droplevel(2) and ("now", r) in T.index.droplevel(2)}
    order = sorted(v, key=lambda r: v[r][0][0])
    f, a = plt.subplots(figsize=(3.35, 0.4 + 0.205 * len(order)))
    a.axvline(0, color=ZERO, lw=0.7, zorder=1)
    for y, r in enumerate(order):
        for (m, lo, hi), color, dy in zip(v[r], (ORANGE, BLUE), (0.15, -0.15)):
            a.hlines(y + dy, lo, hi, color=color, lw=1.1, zorder=2)
            a.scatter([m], [y + dy], s=19, color=color, edgecolor="white", lw=0.6, zorder=3)
    a.set_yticks(range(len(order)), [SAY[r] for r in order], fontsize=7, color=INK)
    a.set_ylim(-0.6, len(order) - 0.4)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    a.set_xlabel("change in AUROC of the average of 12 detectors", fontsize=7)
    dot = lambda c: Line2D([], [], color=c, marker="o", ms=4, lw=1.1)
    a.legend([dot(ORANGE), dot(BLUE)], ["consecutive records, dated drift", "random windows, injected"], loc="lower center", bbox_to_anchor=(0.2, 0.99), ncol=2, frameon=False, fontsize=7, handlelength=1.4, columnspacing=1.0)
    f.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


def predictions(T, s, out):
    """What clean data say in advance against what happened, one point per table."""
    f, ax = plt.subplots(1, 2, figsize=(3.35, 1.75), gridspec_kw=dict(wspace=0.62))
    gap = (change(T, "now", "divide", A) - change(T, "now", "divide", f"rd_{A}")).dropna()
    lift = change(T, "forward", "divide", A)
    for a, d, q, xl, yl in ((ax[0], lift, "gain_divide", r"rms$(D)$ / mean$(D)$", "gain in AUROC"), (ax[1], gap, "gap", r"rms$(D)\cdot$rms$(1/D)$", "gap between windows")):
        x, scheduled = s[q].reindex(d.index), (s.kind == "scheduled").reindex(d.index)
        a.axhline(0, color=ZERO, lw=0.7, zorder=1)
        a.scatter(x[~scheduled], d[~scheduled], s=12, color=INK, lw=0, alpha=0.75, zorder=3)
        a.scatter(x[scheduled], d[scheduled], s=13, facecolor="white", edgecolor=INK, lw=0.7, zorder=3)
        a.set_xscale("log")
        ticks = [t for t in (1, 1.5, 2, 3, 5, 10, 20, 50, 100) if x.min() * 0.95 <= t <= x.max() * 1.1]
        ticks = ticks[:: 2 if len(ticks) > 6 else 1]
        a.set_xticks(ticks, [f"{t:g}" for t in ticks])
        a.minorticks_off()
        a.grid(color=GRID, lw=0.5, zorder=0)
        a.set_xlabel("predicted: " + xl, fontsize=6.8)
        a.set_ylabel("measured: " + yl, fontsize=6.8, labelpad=1)
    dot = lambda **k: Line2D([], [], marker="o", ls="", ms=4, **k)
    f.legend([dot(color=INK), dot(markerfacecolor="white", markeredgecolor=INK)], ["event records", "scheduled records"], loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False, fontsize=7, handletextpad=0.1)
    f.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


def ranking(ranks, D, out):
    """Slope chart: place of every detector in the usual protocol and on two dated changes of consecutive records."""
    columns = [(g, t) for g, t in (("usual", "random,\ninjected"), ("past", "consecutive,\n$P_1$ to $P_2$"), ("consecutive", "consecutive,\n$P_2$ to $P_3$")) if (ranks.evaluation == g).any()]
    v = pd.DataFrame({g: ranks[ranks.evaluation == g].set_index("table")[D].rank(axis=1).mean() for g, _ in columns})
    v = v.rank(method="first")  # places, the highest is best
    x = np.arange(len(columns))
    f, a = plt.subplots(figsize=(3.35, 3.0))
    for d in D:
        color, w = (ORANGE, 1.7) if d in HISTORY else (BLUE, 1.7) if v.usual[d] > len(D) - 3 else ("#c4c4c4", 0.9)
        a.plot(x, v.loc[d], color=color, lw=w, zorder=3 if w > 1 else 2, solid_capstyle="round", solid_joinstyle="round")
        a.scatter(x, v.loc[d], s=12, color=color, edgecolor="white", lw=0.5, zorder=4)
        for at, g, ha in ((-0.07, "usual", "right"), (x[-1] + 0.07, "consecutive", "left")):
            a.text(at, v.loc[d, g], LABEL.get(d, d), ha=ha, va="center", fontsize=6.6, color=INK)
    a.set_xticks(x, [t for _, t in columns], fontsize=7)
    a.set_xlim(-1.05, x[-1] + 1.05)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.tick_params(length=0)
    line = lambda c: Line2D([], [], color=c, lw=1.7, marker="o", ms=3.6)
    f.legend([line(ORANGE), line(BLUE), line("#c4c4c4")], ["compare with past blocks", "top three on random edits", "others"], loc="lower center", bbox_to_anchor=(0.52, 0.87), ncol=3, frameon=False, fontsize=6.8, handlelength=1.4, columnspacing=1.0)
    f.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


def every_table(T, s, out):
    """One stem per table: what `divide` does on consecutive records with dated drift, and what the usual protocol says about it."""
    v = pd.concat([change(T, "now", "divide", A), change(T, "now", "divide", f"ri_{A}")], axis=1, keys=["real", "usual"]).dropna()
    groups = [("event records", v[s.kind.reindex(v.index) == "event"]), ("scheduled records", v[s.kind.reindex(v.index) == "scheduled"])]
    f, ax = plt.subplots(1, 2, figsize=(7.0, 1.6), sharey=True, gridspec_kw=dict(wspace=0.03, width_ratios=[len(g) + 1 for _, g in groups]))
    for a, (name, g) in zip(ax, groups):
        g = g.sort_values("real")
        x = np.arange(len(g))
        a.axhline(0, color=ZERO, lw=0.7, zorder=1)
        a.vlines(x, g.real.clip(upper=0), g.real.clip(lower=0), color=ORANGE, lw=1.3, zorder=2)
        a.scatter(x, g.real, s=17, color=ORANGE, edgecolor="white", lw=0.5, zorder=4)
        a.scatter(x, g.usual, s=13, color=BLUE, edgecolor="white", lw=0.5, zorder=3)
        a.set_xlim(-1, len(g))
        a.set_xticks([])
        a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        a.set_xlabel(f"{len(g)} tables with {name}", fontsize=7)
    ax[1].spines["left"].set_visible(False)
    ax[1].tick_params(axis="y", length=0)
    ax[0].set_ylabel("change in AUROC", fontsize=7)
    dot = lambda c: Line2D([], [], color=c, marker="o", ms=4, ls="")
    f.legend([dot(ORANGE), dot(BLUE)], ["consecutive records, dated drift", "random windows, injected"], loc="lower center", bbox_to_anchor=(0.5, 0.9), ncol=2, frameon=False, fontsize=7, handletextpad=0.1)
    f.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


def example(out, key="japan_npa_traffic_accidents"):
    """Design effects of the columns of one table, from clean records alone. The table was chosen because everybody knows what a crash report is."""
    from repairs import forecast

    z = forecast(key, "forward")
    D, keep = z["D"], z["keep"]
    english = {"hour": "hour", "昼夜": "day or night", "天候": "weather", "路面状態": "road surface"}
    f, a = plt.subplots(figsize=(3.35, 0.95))
    r = np.random.default_rng(3)
    y = np.where(keep, r.uniform(-0.28, 0.28, len(D)), 0)
    a.plot([1, 1], [-0.8, 0.42], color=ZERO, lw=0.7, zorder=1)
    a.scatter(D[keep], y[keep], s=15, color="#9a9a9a", edgecolor="white", lw=0.5, zorder=3)
    a.scatter(D[~keep], y[~keep], s=24, color=ORANGE, edgecolor="white", lw=0.6, zorder=3)
    place = {"hour": (2, -11, "center"), "昼夜": (0, 7, "center"), "天候": (0, 7, "center"), "路面状態": (-2, -11, "center")}
    for c, d, k in zip(z["cols"], D, keep):
        if not k:
            dx, dy, ha = place[c]
            a.annotate(english[c], (d, 0), (dx, dy), textcoords="offset points", ha=ha, fontsize=7, color=INK)
    a.text(0.95, 0.55, f"{keep.sum()} others: age, vehicle, road shape, ...", ha="left", fontsize=7, color=INK)
    a.set_xscale("log")
    a.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    a.minorticks_off()
    a.set_xlim(0.62, 115)
    a.set_ylim(-0.8, 1.0)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xlabel("design effect $D$ of the mean of 100 consecutive reports (1: like random rows)", fontsize=6.8)
    f.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


if __name__ == "__main__":
    tag, pre = ("_dev", "dev_") if sys.argv[1:] == ["development"] else ("", "")
    s = pd.read_csv(f"{ROOT}/tables/periods{tag}.csv", index_col="table")
    T = pd.read_csv(f"{ROOT}/tables/repairs{tag}.csv", keep_default_na=True).set_index(["contrast", "repair", "table"])
    ranks = pd.read_csv(f"{ROOT}/tables/periods{tag}_ranks.csv")
    D = json.load(open(f"{ROOT}/tables/periods{tag}.json"))["detectors"]
    folder = f"{ROOT}/tex/fig"
    os.makedirs(folder, exist_ok=True)
    if not tag:
        example(f"{folder}/example.pdf")
    cells(T, f"{folder}/{pre}cells.pdf", None if tag else pd.read_csv(f"{ROOT}/tables/ordered.csv", index_col="table"))
    repairs(T, f"{folder}/{pre}repairs.pdf")
    predictions(T, s, f"{folder}/{pre}predictions.pdf")
    ranking(ranks, D, f"{folder}/{pre}ranking.pdf")
    every_table(T, s, f"{folder}/{pre}tables.pdf")
