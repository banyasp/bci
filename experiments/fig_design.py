"""Diagram of the training and scoring design (2026-12-06 design: per-second scoring, aligned training target).

    python -m experiments.fig_design      # -> figures/design_training_scoring.png

A toy timeline (not real data) with three events, showing (A) how a model's per-second YES/NO decisions are scored,
(B) the training target built from the same windows, (C) which seconds of input a decision credited to tau reads.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from . import data as D

INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
WIN, BLUE, ORANGE, RED, GREEN = "#e7f1fb", "#257de0", "#f47230", "#ec4647", "#008a17"
DA, DR, SIG = 2, 5, 1.5
EV = [100, 105, 121]                       # toy events: two with overlapping windows, one missed
T0, T1 = 92, 132
FLAG = {97, 99, 100, 101, 102, 103, 104, 108, 111, 112, 116, 127}   # toy model YES seconds


def windows():
    return {t for e in EV for t in range(e - DA, e + DR + 1)}


def setup(ax, title):
    ax.set_xlim(T0 - 0.5, T1 + 0.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.set_yticks([])
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=6)
    for e in EV:
        ax.add_patch(Rectangle((e - DA - 0.5, ax.get_ylim()[0]), DA + DR + 1, ax.get_ylim()[1] - ax.get_ylim()[0],
                               color=WIN, zorder=0, linewidth=0))


def main():
    W = windows()
    fig = plt.figure(figsize=(15, 11.2), facecolor="white")
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 1.15, 0.95], hspace=0.55, left=0.06, right=0.70, top=0.9, bottom=0.06)

    # ---- A. scoring
    ax = fig.add_subplot(gs[0]); ax.set_ylim(-1.6, 2.2); setup(ax, "A. Scoring (evaluation): every second is a decision")
    for e in EV:
        hit = any(t in FLAG for t in range(e - DA, e + DR + 1))
        ax.plot([e, e], [1.15, 1.75], color=INK, linewidth=2)
        ax.scatter([e], [1.75], s=70, color=GREEN if hit else RED, zorder=3, marker="v")
        ax.text(e, 2.0, f"event t={e}\n{'hit (TP)' if hit else 'missed (FN)'}", ha="center", fontsize=7.5,
                color=GREEN if hit else RED)
        ax.annotate("", xy=(e + DR + 0.5, 0.95), xytext=(e - DA - 0.5, 0.95),
                    arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1))
    ax.text(EV[2] + 1.5, 0.62, "acceptance window [t−2, t+5]", fontsize=7.5, color=BLUE, ha="center")
    for t in range(T0, T1 + 1):
        on = t in FLAG
        col = (GREEN if t in W else RED) if on else "white"
        ax.add_patch(Rectangle((t - 0.42, -0.45), 0.84, 0.9, facecolor=col, edgecolor=INK2 if not on else col, linewidth=0.6))
    ax.text(T0 - 0.6, 0, "model\nYES?", ha="right", va="center", fontsize=8, color=INK2)
    ax.set_xticks(range(T0, T1 + 1, 2))
    ax.set_xlabel("second τ", fontsize=8, color=INK2)
    tp = len(FLAG & W); fp = len(FLAG - W)
    ax.text(T0, -1.35, f"Toy example: {len(FLAG)} YES seconds: {tp} inside some window (TP, green), {fp} outside all windows (FP, red). "
            f"2 of 3 events hit.", fontsize=8, color=INK2)

    # ---- B. training target
    ax = fig.add_subplot(gs[1]); ax.set_ylim(-0.15, 1.35); setup(ax, "B. Training target (same windows): label y(τ) and sample weight w(τ)")
    ts = np.arange(T0, T1 + 1)
    yv = np.array([1 if t in W else 0 for t in ts])
    gw = np.array([max([np.exp(-(t - e) ** 2 / (2 * SIG ** 2)) for e in EV if e - DA <= t <= e + DR] or [0]) for t in ts])
    ax.bar(ts - 0.2, np.where(yv == 1, gw, 0), width=0.38, color=BLUE, label="w, Gaussian (peak at t, σ = 1.5 s)")
    ax.bar(ts + 0.2, np.where(yv == 1, 1.0, 0), width=0.38, color=ORANGE, alpha=0.8, label="w, flat")
    ax.bar(ts, np.where(yv == 0, 0.12, 0), width=0.7, color="#9c9c9c", label="negative (y = 0), weight 1 (bar not to scale)")
    ax.step(ts, yv * 1.18, where="mid", color=INK, linewidth=1.2, label="label y(τ) = 1 inside a window")
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.32))
    ax.set_xticks(range(T0, T1 + 1, 2))

    # ---- C. input window
    ax = fig.add_subplot(gs[2]); ax.set_ylim(-0.3, 2.6); setup(ax, "C. What a decision credited to second τ reads (here τ = 101)")
    tau = 101
    ax.plot([tau, tau], [-0.2, 2.4], color=INK, linewidth=1.5, linestyle=(0, (3, 2)))
    ax.text(tau, 2.45, "τ", ha="center", fontsize=10)
    ax.add_patch(Rectangle((tau - 0.5, 1.5), 7, 0.6, color=BLUE, alpha=0.85))
    ax.text(tau + 7, 1.8, "fMRI: 215 parcels × seconds τ … τ+6", ha="left", va="center", fontsize=8.5, color=INK)
    ax.add_patch(Rectangle((tau - 2.5, 0.55), 7, 0.6, color=ORANGE, alpha=0.85))
    ax.text(tau + 5, 0.85, "pupil: peak, slope, area of each 1 s chunk, τ−2 … τ+4", ha="left", va="center", fontsize=8.5, color=INK)
    ax.add_patch(Rectangle((tau - 30.5 if tau - 30.5 > T0 else T0 - 0.5, 0.0), min(30, tau - T0), 0.35, color=ORANGE, alpha=0.35))
    ax.text(tau + 1, 0.17, "← pupil baseline: previous 30 s (pupil level at τ compared with it)", fontsize=8, color=INK2, va="center")
    ax.annotate("decision credited to τ; computable at ≈ τ+6", xy=(tau + 6.5, 2.1), xytext=(tau + 9, 2.35), fontsize=8, color=INK2,
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax.set_xticks(range(T0, T1 + 1, 2))

    # ---- side panel: definitions
    tx = fig.add_axes([0.72, 0.06, 0.27, 0.84]); tx.axis("off")
    txt = (
        "Definitions (2026-12-06 design)\n\n"
        "Event: a win-probability change ≥ 0.10 at second t\n(40 in 9 clips). Scoring always uses these 40.\n\n"
        "Decision: for each second τ of each viewer × clip, the model's\nscore; YES when the score passes the threshold.\n"
        "Threshold = alert rate (share of seconds flagged),\nswept over 60 values → one curve.\n\n"
        "Acceptance window: [t − δa, t + δr], δa = 2, δr = 5\n(8 seconds, cut at clip edges).\n\n"
        "Recall = TP ÷ (TP + FN), over EVENTS:\n  TP = event with ≥ 1 YES second in its window\n  FN = event with none\n\n"
        "Precision = TP ÷ (TP + FP), over YES SECONDS:\n  TP = YES second inside any window\n       (overlapping windows: counted once)\n"
        "  FP = YES second outside all windows\n  A run of YES across a window = 8 TPs.\n\n"
        "False positives / min = FP seconds ÷ minutes watched.\n\n"
        "Event AP = area under the precision-recall curve\n(interpolated, over the 60 alert rates).\n"
        "Chance precision = share of seconds in a window = 8.6%.\n\n"
        "Training target: y(τ) = 1 if t − 2 ≤ τ ≤ t + 5 for some\ntraining event, else 0. Training events: the 40 big\n"
        "swings, or all 260 plays (\"every play\").\n"
        "Weight: Gaussian exp(−(τ−t)²/(2·1.5²)) (1 at t; .41 at\nt−2; .004 at t+5) or flat 1; negatives 1; classes\n"
        "rebalanced to equal total weight; enters each model's\nloss as a per-sample weight.\n\n"
        "No alarm unit, no silence period, no output shift.\n"
        "Inputs may read a few seconds past τ (semi-causal).")
    tx.text(0, 1, txt, va="top", fontsize=8.6, color=INK, family="DejaVu Sans", linespacing=1.35)
    fig.suptitle("How models are trained and scored (toy timeline, not real data)", x=0.06, ha="left", fontsize=15, color=INK)
    out = D.REPO / "figures/design_training_scoring.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
