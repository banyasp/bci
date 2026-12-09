"""Figure 1: home-team win probability for one game with big swings,
plus a no-swing control game. Reads possessions.csv from the repo root
(built by build_possessions.py). Edit GAMES below to plot other games.

Usage: python make_fig1.py   ->  wp_figure.pdf and wp_figure.png
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import pandas as pd

CSV = "possessions.csv"   # repo root; columns game, time_s, wp_before, wp_after, abs_dwp
# game number: (title, clip length in s)
GAMES = {
    4: ("Game 4: St. Mary's vs. Purdue", 413),
    7: ("Game 7: Indiana vs. New Mexico St. (no big swings)", 346),
}
THRESH = 0.10            # big swing: |dWP| >= 10 points
WIN_BEFORE, WIN_AFTER = 2, 5   # acceptance window [T-2, T+5] (Section V)

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
WP_COLOR, SWING_COLOR = "#257de0", "#f47230"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK, "text.color": INK,
})

df = pd.read_csv(CSV)
fig, axes = plt.subplots(len(GAMES), 1, figsize=(3.5, 3.6), sharex=True)

for ax, (g, (title, length)) in zip(axes, GAMES.items()):
    d = df[df.game == g].sort_values("time_s")
    # Step curve: WP holds its value until the next update.
    t = [0] + d.time_s.tolist() + [length]
    wp = [d.wp_before.iloc[0]] + d.wp_after.tolist() + [d.wp_after.iloc[-1]]
    wp = [100 * w for w in wp]

    big = d[d.abs_dwp >= THRESH]
    for _, r in big.iterrows():
        ax.axvspan(r.time_s - WIN_BEFORE, r.time_s + WIN_AFTER,
                   color=SWING_COLOR, alpha=0.18, lw=0, zorder=1)
    ax.step(t, wp, where="post", color=WP_COLOR, lw=1.2, zorder=3)
    for _, r in big.iterrows():  # highlight the jump itself
        ax.plot([r.time_s, r.time_s], [100 * r.wp_before, 100 * r.wp_after],
                color=SWING_COLOR, lw=2.2, solid_capstyle="round", zorder=4)
    # Every play as a tick along the bottom.
    ax.plot(d.time_s, [-6] * len(d), "|", color=INK2, ms=5, mew=0.8,
            clip_on=False, zorder=2)

    ax.set_title(title, loc="left", pad=3)
    ax.set_ylim(-10, 105)
    ax.set_yticks([0, 50, 100])
    ax.set_xlim(0, max(l for _, l in GAMES.values()))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylabel("Home WP (%)")

axes[-1].set_xlabel("Time from clip start (s)")
handles = [
    mlines.Line2D([], [], color=WP_COLOR, lw=1.2, label="Win probability"),
    mlines.Line2D([], [], color=SWING_COLOR, lw=2.2,
                  label=r"Big swing ($|\Delta$WP$| \geq 10$)"),
    mpatches.Patch(color=SWING_COLOR, alpha=0.25, lw=0,
                   label="Scoring window"),
    mlines.Line2D([], [], color=INK2, marker="|", ls="", ms=5, mew=0.8,
                  label="Any play"),
]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
           fontsize=7, bbox_to_anchor=(0.5, -0.01), handlelength=1.6,
           columnspacing=1.2)
fig.tight_layout(rect=(0, 0.1, 1, 1), h_pad=0.6)
fig.savefig("wp_figure.pdf", bbox_inches="tight")
fig.savefig("wp_figure.png", dpi=300, bbox_inches="tight")
