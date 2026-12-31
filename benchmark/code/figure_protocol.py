"""Draw the protocol diagram: python figure_protocol.py -> tex/fig/protocol.pdf"""

import numpy as np
from figures_periods import BLUE, INK, ORANGE, ROOT, SUB, plt
from matplotlib.patches import Patch, Rectangle

LEARN, SCALE = "#8c8c8c", "#d9d9d9"
START, WIDTH, CHUNKS, H = (0.0, 1.12, 2.24), 1.0, 12, 0.46


def period(a, k, y, colours):
    """One period as a row of chunks, coloured by what they are used for."""
    w = WIDTH / len(colours)
    for i, c in enumerate(colours):
        a.add_patch(Rectangle((START[k] + i * w, y), w * 0.86, H, facecolor=c or "none", edgecolor="#c4c4c4" if c is None else "none", lw=0.5))


if __name__ == "__main__":
    f, a = plt.subplots(figsize=(3.33, 2.34))
    r = np.random.default_rng(3)
    L, S, C, D, N = LEARN, SCALE, BLUE, ORANGE, None
    V = "#4e9478"
    rows = [
        ("chronological", {1: [L, L, N, S, S, N, V, V, N, C, C, C], 2: [D] * CHUNKS}),
        ("whole periods", {0: [L, L, L, N, S, S, S, N, V, V, V, V], 1: [C] * CHUNKS, 2: [D] * CHUNKS}),
        ("forward", {1: [L, S, L, S, S, L, N, C, C, C, C, C], 2: [D] * CHUNKS}),
        ("interleaved", {1: [C, L, C, C, C, L, N, C, L, C, C, C], 2: [D] * CHUNKS}),
        ("second change", {0: [C, C, L, C, C, N, L, C, C, L, C, C], 1: [D] * CHUNKS}),
    ]
    for i, (name, use) in enumerate(rows):
        y = -i * 0.72
        a.text(-0.06, y + H / 2, name, ha="right", va="center", fontsize=7.5, color=INK)
        for k in range(3):
            if k in use:
                period(a, k, y, use[k])
            else:
                a.plot([START[k], START[k] + WIDTH * 0.99], [y + H / 2] * 2, color="#d0d0d0", lw=0.6)
    y = -len(rows) * 0.72 - 0.12
    a.text(-0.06, y + H / 2, "random", ha="right", va="center", fontsize=7.5, color=INK)
    x = np.sort(r.random(64)) * WIDTH + START[1]
    for j, v in enumerate(x):
        a.plot([v, v], [y, y + H], color=ORANGE if r.random() < 0.5 else BLUE, lw=0.8, solid_capstyle="butt")
    for k in (0, 2):
        a.plot([START[k], START[k] + WIDTH * 0.99], [y + H / 2] * 2, color="#d0d0d0", lw=0.6)
    a.text(START[2] + WIDTH / 2, y + H / 2 + 0.04, "random rows of $P_2$\nwith injected changes", ha="center", va="center", fontsize=6.6, color=SUB, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    for k in range(3):
        a.text(START[k] + WIDTH / 2, 0.62, f"$P_{k + 1}$", ha="center", fontsize=8, color=INK)
    a.annotate("", (START[2] + WIDTH, 1.02), (0, 1.02), arrowprops=dict(arrowstyle="->", color=SUB, lw=0.6))
    a.text(START[1] + WIDTH / 2, 1.08, "time", ha="center", va="bottom", fontsize=7, color=SUB)
    a.legend(
        [Patch(facecolor=c) for c in (LEARN, SCALE, V, BLUE, ORANGE)], ["fit", "calibrate", "select", "reference test", "later or edited"],
        loc="upper center", bbox_to_anchor=(0.42, 0.02), ncol=5, fontsize=6.2, handlelength=0.9, handletextpad=0.4, columnspacing=0.7,
    )  # fmt: skip
    a.set_xlim(-0.72, START[2] + WIDTH + 0.02)
    a.set_ylim(y - 0.08, 1.3)
    a.axis("off")
    f.savefig(f"{ROOT}/tex/fig/protocol.pdf", bbox_inches="tight", pad_inches=0.02)
