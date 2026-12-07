# Plots the processed pupil inputs and window features for all 9 games, each with
# its target labels drawn underneath on the same time axis.
#
#   python plot_inputs.py   ->   figures/pupil.png, figures/feature_peak.png,
#                                figures/feature_slope.png, figures/feature_auc.png

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec

PROC_DIR = os.path.join("data", "processed")
LABEL_DIR = os.path.join("data", "labels")
OUT_DIR = "figures"
PUPIL_HZ = 20
BAD_IDS = {"1"}          # subject "1" (older arrays only): mostly missing, excluded from the mean
IDS = [str(x) for x in np.load(os.path.join("data", "processed", "subject_ids.npy"))]
BAD_SUBJECT = IDS.index("1") if "1" in IDS else None

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SUBJECT_INK = "#8c8c8c"
MEAN_INK = "#257de0"     # blue
EVENT_INK = "#ec4647"    # red

FEATURES = {0: ("peak", "Peak dilation (z, relative to window start)"),
            1: ("slope", "Slope (z per second)"),
            2: ("auc", "Area under curve (z·s, relative to window start)")}


def game_titles():
    s = pd.read_csv(os.path.join(LABEL_DIR, "label_summary.csv"))
    return {int(r.game): (r.teams, int(r.events)) for r in s.itertuples()}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def draw_game(cell, fig, t, data, labels, t_labels, title, ylim, xlabel, sharey_ax):
    """One game: data panel on top, label strip below, shared x."""
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=cell, height_ratios=[5, 1], hspace=0.08)
    ax = fig.add_subplot(sub[0], sharey=sharey_ax)
    lab = fig.add_subplot(sub[1], sharex=ax)

    # Shade event seconds/windows in the data panel so the response is easy to find
    on = np.flatnonzero(labels)
    for k in on:
        ax.axvspan(t_labels[k], t_labels[k] + 1, color=EVENT_INK, alpha=0.12, linewidth=0)

    for s in range(data.shape[0]):
        ax.plot(t, data[s], color=SUBJECT_INK, alpha=0.35, linewidth=0.5)
    good = [s for s in range(data.shape[0]) if s != BAD_SUBJECT]
    ax.plot(t, data[good].mean(0), color=MEAN_INK, linewidth=1.6)

    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left", pad=4)
    style(ax)
    ax.tick_params(labelbottom=False)

    lab.fill_between(t_labels, 0, labels, step="post", color=EVENT_INK, linewidth=0)
    lab.set_ylim(0, 1.05)
    lab.set_yticks([0, 1])
    lab.set_xlabel(xlabel, fontsize=8, color=TEXT_2)
    style(lab)
    lab.grid(False)
    return ax


def make_figure(name, suptitle, ylabel, xlabel, get_data, label_file, x_scale):
    titles = game_titles()
    games = {g: get_data(g) for g in range(1, 10)}
    allv = np.concatenate([d.ravel() for d in games.values()])
    lo, hi = allv.min(), allv.max()
    pad = 0.04 * (hi - lo)

    fig = plt.figure(figsize=(20, 13), facecolor="white")
    outer = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.12,
                             left=0.05, right=0.99, top=0.90, bottom=0.05)
    first = None
    for i, g in enumerate(range(1, 10)):
        d = games[g]
        labels = np.load(os.path.join(LABEL_DIR, label_file.format(g=g))).astype(float)
        t = np.arange(d.shape[1]) / x_scale
        t_labels = np.arange(len(labels), dtype=float)
        teams, n_ev = titles[g]
        ax = draw_game(outer[i // 3, i % 3], fig, t, d, labels, t_labels,
                       f"Game {g} · {teams} · {n_ev} event{'s' if n_ev != 1 else ''}",
                       (lo - pad, hi + pad), xlabel, first)
        first = first or ax
        if i % 3 == 0:
            ax.set_ylabel(ylabel, fontsize=8.5, color=TEXT_2)

    fig.suptitle(suptitle, x=0.05, ha="left", fontsize=15, color=TEXT, y=0.975)
    fig.text(0.05, 0.935,
             f"Gray: each of the {len(IDS)} subjects  ·  Blue: average of {len(IDS) - (BAD_SUBJECT is not None)} subjects"
             f"{' (subject 1 excluded, mostly missing)' if BAD_SUBJECT is not None else ''}  "
             "·  Red: target label (shaded above, strip below)",
             fontsize=10, color=TEXT_2)
    path = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("saved", path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    make_figure("pupil", "Pupil trace per game (20 Hz, z-scored per subject, no luminance regression)",
                "Pupil (z)", "Time (s)  ·  red strip = labels_game (event second)",
                lambda g: np.load(os.path.join(PROC_DIR, f"pupil_game{g}.npy")),
                "labels_game{g}.npy", PUPIL_HZ)
    for j, (key, ylabel) in FEATURES.items():
        make_figure(f"feature_{key}", f"Window feature: {key} (5 s windows, 1 s step)",
                    ylabel, "Window start (s)  ·  red strip = labels_windows_game",
                    lambda g, j=j: np.load(os.path.join(PROC_DIR, f"features_game{g}.npy"))[:, :, j],
                    "labels_windows_game{g}.npy", 1)


if __name__ == "__main__":
    main()
