# Same figures as plot_inputs.py, but the strip under each game shows EVERY win-probability change (all 260 rows of
# possessions.csv) as a spike whose height is the size of the change |dWP|. Big swings (|dWP| >= 0.10, the 40 target
# events) are red; smaller changes are gray. A dashed line marks the 0.10 threshold.
#
#   python plot_inputs_allplays.py   ->   figures/pupil_allplays.png, figures/feature_{peak,slope,auc}_allplays.png
#
# Spikes sit at the second the win probability changed (time_s), on the same time axis as the data above. In the
# window-feature figures the x axis is the window start, and window k covers seconds k..k+4, so a play at second e
# falls in windows e-4..e (the features respond to the left of the spike).

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec

from plot_inputs import (PROC_DIR, OUT_DIR, PUPIL_HZ, BAD_SUBJECT, TEXT, TEXT_2, GRID, SUBJECT_INK, MEAN_INK,
                         EVENT_INK, FEATURES, IDS, game_titles, style)

THRESH = 0.10
SMALL_INK = "#8c8c8c"
PLAY_LINE = "#b3b3b3"
POSS = pd.read_csv("possessions.csv")


def draw_game(cell, fig, t, data, plays, title, ylim, xlabel, ymax_strip, sharey_ax):
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=cell, height_ratios=[4, 1.6], hspace=0.08)
    ax = fig.add_subplot(sub[0], sharey=sharey_ax)
    lab = fig.add_subplot(sub[1], sharex=ax)

    big = plays[plays.abs_dwp >= THRESH - 1e-9]
    small = plays[plays.abs_dwp < THRESH - 1e-9]
    for e in small.time_s:                                  # every smaller play: faint line in the data panel
        ax.axvline(e + 0.5, color=PLAY_LINE, alpha=0.5, linewidth=0.5, zorder=0)
    for e in big.time_s:                                    # big swings: shaded second, as in plot_inputs.py
        ax.axvspan(e, e + 1, color=EVENT_INK, alpha=0.18, linewidth=0, zorder=0)

    for s in range(data.shape[0]):
        ax.plot(t, data[s], color=SUBJECT_INK, alpha=0.35, linewidth=0.5)
    good = [s for s in range(data.shape[0]) if s != BAD_SUBJECT]
    ax.plot(t, data[good].mean(0), color=MEAN_INK, linewidth=1.6)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left", pad=4)
    style(ax)
    ax.tick_params(labelbottom=False)

    sq = np.sqrt                                            # square-root scale: small changes stay visible
    lab.vlines(small.time_s + 0.5, 0, sq(small.abs_dwp), color=SMALL_INK, linewidth=1.0)
    lab.vlines(big.time_s + 0.5, 0, sq(big.abs_dwp), color=EVENT_INK, linewidth=1.6)
    lab.scatter(big.time_s + 0.5, sq(big.abs_dwp), s=8, color=EVENT_INK, zorder=3)
    lab.scatter(plays.time_s + 0.5, np.full(len(plays), -0.035), marker="|", s=18, linewidths=0.8,
                color=np.where(plays.abs_dwp >= THRESH - 1e-9, EVENT_INK, SMALL_INK), clip_on=False)
    lab.axhline(sq(THRESH), color=TEXT_2, linewidth=0.7, linestyle=(0, (3, 3)))
    lab.set_ylim(-0.06, sq(ymax_strip))
    ticks = [0, 0.01, THRESH, 0.3]
    lab.set_yticks(sq(ticks))
    lab.set_yticklabels(["0", ".01", ".10", ".30"])
    lab.set_ylabel("|ΔWP|", fontsize=8, color=TEXT_2)
    lab.set_xlabel(xlabel, fontsize=8, color=TEXT_2)
    style(lab)
    lab.grid(False)
    return ax


def make_figure(name, suptitle, ylabel, xlabel, get_data, x_scale):
    titles = game_titles()
    games = {g: get_data(g) for g in range(1, 10)}
    allv = np.concatenate([d.ravel() for d in games.values()])
    lo, hi = allv.min(), allv.max()
    pad = 0.04 * (hi - lo)
    ymax_strip = POSS.abs_dwp.max() * 1.08

    fig = plt.figure(figsize=(20, 14), facecolor="white")
    outer = fig.add_gridspec(3, 3, hspace=0.38, wspace=0.14, left=0.05, right=0.99, top=0.89, bottom=0.05)
    first = None
    for i, g in enumerate(range(1, 10)):
        d = games[g]
        plays = POSS[POSS.game == g]
        teams, n_ev = titles[g]
        t = np.arange(d.shape[1]) / x_scale
        ax = draw_game(outer[i // 3, i % 3], fig, t, d, plays,
                       f"Game {g} · {teams} · {n_ev} big swing{'s' if n_ev != 1 else ''} · {len(plays)} WP changes",
                       (lo - pad, hi + pad), xlabel, ymax_strip, first)
        first = first or ax
        if i % 3 == 0:
            ax.set_ylabel(ylabel, fontsize=8.5, color=TEXT_2)

    fig.suptitle(suptitle, x=0.05, ha="left", fontsize=15, color=TEXT, y=0.975)
    fig.text(0.05, 0.935,
             f"Gray traces: each of the {len(IDS)} subjects (no luminance regression)  ·  Blue: their average  ·  "
             "Strip: every win-probability change, spike height = |ΔWP|; red = big swing (|ΔWP| ≥ 0.10, the 40 "
             "targets), gray = smaller change (220)",
             fontsize=10, color=TEXT_2)
    fig.text(0.05, 0.917,
             "Strip uses a square-root scale so small changes stay visible; a tick under the strip marks every change. "
             "Above: red shading = big-swing second; thin gray lines = smaller changes. Games 7 and 9 were blowouts "
             "(largest change 0.010 and 0.003).",
             fontsize=10, color=TEXT_2)
    path = os.path.join(OUT_DIR, f"{name}_allplays.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("saved", path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    make_figure("pupil", "Pupil trace per game, with every win-probability change",
                "Pupil (z)", "Time (s)",
                lambda g: np.load(os.path.join(PROC_DIR, f"pupil_game{g}.npy")), PUPIL_HZ)
    for j, (key, ylabel) in FEATURES.items():
        make_figure(f"feature_{key}", f"Window feature: {key} (5 s windows, 1 s step), with every win-probability change",
                    ylabel, "Window start (s)  ·  window k covers seconds k..k+4, so a play at second e is in windows e−4..e",
                    lambda g, j=j: np.load(os.path.join(PROC_DIR, f"features_game{g}.npy"))[:, :, j], 1)


if __name__ == "__main__":
    main()
