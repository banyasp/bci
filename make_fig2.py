"""Figure 2: system pipeline diagram (pupil + fMRI -> fused detector).
Usage: python make_fig2.py  ->  pipeline.pdf and pipeline.png
Sized for a two-column IEEE figure* (7.16 in wide).
Pupil steps follow process_pupil.py; model steps follow Sections V-VI.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, INK2 = "#191919", "#666666"
PUPIL = ("#e3effc", "#257de0")   # (fill, edge)
FMRI = ("#fde9df", "#f47230")
LABEL = ("#f2f2f2", "#666666")
OUT = ("#ffffff", "#191919")

plt.rcParams.update({"font.family": "serif", "font.size": 6.0,
                     "mathtext.fontset": "dejavuserif"})
fig, ax = plt.subplots(figsize=(7.16, 2.6))
ax.set_xlim(-1.5, 101)
ax.set_ylim(0, 40)
ax.axis("off")

W, H = 11.8, 7.6
COLS = [7, 20, 33, 46, 59, 72]
yP, yF, yL = 34, 20, 6


def box(x, y, text, style, w=W, h=H, dashed=False):
    fill, edge = style
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0,rounding_size=0.9",
        fc=fill, ec=edge, lw=0.9, ls=(0, (3, 2)) if dashed else "-", zorder=2))
    ax.text(x, y, text, ha="center", va="center", color=INK, zorder=3,
            linespacing=1.2)


def arrow(p0, p1, color=INK2, dashed=False, style="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=6, lw=0.8, color=color,
        ls=(0, (3, 2)) if dashed else "-", connectionstyle=style, zorder=1,
        shrinkA=0, shrinkB=0))


def row(y, items, style, dashed=False):
    """items: list of (column index, text). Arrows join consecutive boxes."""
    for i, (c, t) in enumerate(items):
        box(COLS[c], y, t, style, dashed=dashed)
        if i:
            c0 = items[i - 1][0]
            arrow((COLS[c0] + W / 2, y), (COLS[c] - W / 2, y), color=style[1])


for y, name, col in [(yP, "Pupil", PUPIL[1]), (yF, "fMRI", FMRI[1]),
                     (yL, "Labels", INK2)]:
    ax.text(-1.3, y, name, ha="left", va="center", color=col,
            fontweight="bold", rotation=90, fontsize=6.5)

row(yP, [
    (0, "Pupil area\n(EyeLink,\n1000 Hz)"),
    (1, "Interpolate\nover blinks\n(±75 ms pad)"),
    (2, "Low-pass\n(4 Hz),\nto 20 Hz"),
    (3, "z-score per\nviewer (all\n9 games)"),
    (4, "Window\n[τ, τ+4] s"),
    (5, "Classifier\n→ percentile\n$P_\\mathrm{pupil}$"),
], PUPIL)

row(yF, [
    (0, "fMRI\n(1 volume/s,\nfMRIPrep)"),
    (1, "Align timing\nper viewer"),
    (2, "Atlas regions\nor CorrCA\ncomponents"),
    (4, "Window\n[τ, τ+6] s"),
    (5, "Classifier\n→ percentile\n$P_\\mathrm{fMRI}$"),
], FMRI)

row(yL, [
    (0, "Home-team\nwin prob.\n(per second)"),
    (1, "Events at T:\nbig swings\nor all plays"),
    (2, "Acceptance\nwindow\n[T−2, T+5] s"),
    (3, "Gaussian\nweights\naround T"),
    (5, "Training\ntarget"),
], LABEL, dashed=True)

# Training target -> both classifiers (training only, dashed)
xT = COLS[5]
arrow((xT, yL + H / 2), (xT, yF - H / 2), dashed=True)
xs = xT - W / 2 - 0.6
yMid = (yP + yF) / 2
ax.plot([xT - W / 2, xs, xs, xT - 2.5, xT - 2.5], [yL, yL, yMid, yMid, yMid],
        color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
arrow((xT - 2.5, yMid), (xT - 2.5, yP - H / 2), dashed=True)
ax.text(xs - 0.6, (yL + yF) / 2 - 2, "training\nonly", ha="right", va="center",
        color=INK2, fontsize=5.4, style="italic")

# Fusion and output
xFu, yFu = 84.5, (yP + yF) / 2
box(xFu, yFu, "Fuse\n$s = \\alpha P_\\mathrm{pupil}$\n$+\\,(1-\\alpha)P_\\mathrm{fMRI}$",
    OUT, w=11.6, h=9.5)
arrow((COLS[5] + W / 2, yP), (xFu - 2, yFu + 4.75), color=PUPIL[1],
      style="angle,angleA=0,angleB=90,rad=0")
arrow((COLS[5] + W / 2, yF), (xFu - 2, yFu - 4.75), color=FMRI[1],
      style="angle,angleA=0,angleB=-90,rad=0")

xO = 96.6
box(xO, yFu, "Threshold\n→ flagged\nseconds", OUT, w=8.8, h=9.5)
arrow((xFu + 5.8, yFu), (xO - 4.4, yFu), color=INK)

fig.savefig("pipeline.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
