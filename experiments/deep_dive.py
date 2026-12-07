"""Deep dive into Peter's two preferred models (6 Dec): how they work, their inputs, what they respond to, how they behave.

    python -m experiments.deep_dive      # -> figures/dd_A_*.png, figures/dd_B_*.png, results/grid3/deep_dive.json

Model A (all-plays detector): fMRI only, logistic regression on 215 Schaefer parcels x seconds tau..tau+6 (1,505 inputs),
  trained on every play (Gaussian weights), C = 1e-3 (best validation rule; 8 of 9 folds agree), tested on all 260 plays.
  Preferred operating point: flag the top 41.8% of seconds.
Model B (big-swing detector): pupil (16 inputs) + fMRI shared components (CorrCA on 938 12-mm grey-matter cubes, K = 5
  components x seconds tau..tau+6 = 35 inputs), two logistic regressions (pupil C = 1e-6, fMRI C = 0.1), outputs mixed
  0.25 x pupil percentile + 0.75 x fMRI percentile; trained on every play (Gaussian); best validation rule (modal
  setting in 6 of 9 folds; K = 5 in 7 of 9). Tested on the 40 big swings. Preferred operating point: top 25.9% of seconds.
Final fits use all 9 games (for patterns and brain maps); example clips and event-locked averages use the HELD-OUT
(outer-fold test) predictions saved by the grid, so they show out-of-sample behaviour.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from . import aligned_run as AR
from . import data as D
from . import grid3 as G
from . import grid3_final as GF
from . import nested as N
from . import tgt_common as TC
from .rep_core import GM_DIR

R = D.REPO / "results" / "grid3"
FIG = D.REPO / "figures"
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Subcortical"]
NETL = {"Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention", "SalVentAttn": "Salience / ventral attention",
        "Limbic": "Limbic", "Cont": "Control", "Default": "Default mode", "Subcortical": "Subcortical"}
BLUE, ORANGE, GREEN, GREY, RED = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#ec4647"


def heldout(cfg, target, fam, ev, rule):
    z = np.load(R / target / "preds" / f"{cfg}.npz")
    return {int(k.split("|")[-1]): z[k].astype(float) for k in z.files if k.startswith(f"test|{fam}|{ev}|{rule}|")}


def event_locked(Rg, times, lags=range(-10, 16)):
    """mean and SE over (event x viewer) of the score 1 - alert rate at e + lag."""
    vals = []
    for g, ts in times.items():
        S = 1 - Rg[g]
        T = S.shape[1]
        for e in ts:
            idx = [e + l for l in lags]
            if min(idx) < 0 or max(idx) >= T:
                continue
            vals.append(S[:, idx])
    V = np.concatenate(vals, 0)
    return np.array(list(lags)), V.mean(0), V.std(0) / np.sqrt(len(V)), len(vals)


def example_clip(ax, Rg, g, viewer, alert, title):
    s = 1 - Rg[g][viewer]
    t = np.arange(len(s))
    big, allp = TC.event_times("main")[g], TC.event_times("all")[g]
    for e in allp:
        ax.axvspan(e - 2, e + 5.99, color=GREY, alpha=0.18, lw=0)
    for e in big:
        ax.axvspan(e - 2, e + 5.99, color=RED, alpha=0.25, lw=0)
    ax.plot(t, s, color=BLUE, lw=1.2)
    flag = Rg[g][viewer] <= alert
    ax.scatter(t[flag], np.full(flag.sum(), 1.04), s=4, color="#191919", marker="|")
    ax.axhline(1 - alert, color="#191919", ls="--", lw=1)
    ax.set_ylim(0, 1.08); ax.set_xlim(0, len(s)); ax.set_ylabel("score (1 − alert rate)")
    ax.set_title(title, loc="left", fontsize=10)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)


def pick_viewer(Rg, g, ev):
    aps = [G.ap({g: Rg[g][[v]]}, {g: ev[g]}) for v in range(14)]
    o = np.argsort(aps)
    return int(o[len(o) // 2]), float(np.nanmedian(aps))


def main():
    out = {}
    # ------------------------------------------------------------------ Model A
    cfgA, tgA = "logreg-pupil_a0r4__logreg-schaefer215_a0r6", "all_gauss"
    tg = AR.aligned_targets("all", "gauss")
    mA = G.Atlas("schaefer215", 0, 6); mA.arch = "logreg"
    fA = GF.fit_one(mA, None, 1e-3, D.GAMES, tg)
    names = [str(n) for n in np.load(D.REPO / "data/fmri_registered/schaefer215/names.npy", allow_pickle=True)]
    net = np.array(["Subcortical" if n.startswith("sub_") else n.split("_")[1] for n in names])
    A = fA["a"].reshape(7, 215)                          # second x parcel
    order = np.concatenate([np.flatnonzero(net == k) for k in NETS])
    fig = plt.figure(figsize=(15, 7.5), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.45, left=0.13, right=0.98, top=0.86, bottom=0.08)
    ax = fig.add_subplot(gs[0]); lim = np.abs(A).max()
    ax.imshow(A[:, order].T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    pos, b = [], 0
    for k in NETS:
        n_ = int((net == k).sum()); pos.append(b + n_ / 2); ax.axhline(b - 0.5, color="white", lw=1.5); b += n_
    ax.set_yticks(pos, [f"{NETL[k]} ({int((net == k).sum())})" for k in NETS], fontsize=8)
    ax.set_xticks(range(7), [f"τ+{l}" if l else "τ" for l in range(7)])
    ax.set_title("The 1,505 inputs: 215 parcels (grouped by network) × 7 seconds\ncolour = activation pattern (red: higher when the model says 'play')", loc="left", fontsize=10)
    M = np.array([[A[l, net == k].mean() for l in range(7)] for k in NETS])
    ax2 = fig.add_subplot(gs[1]); l2 = np.abs(M).max()
    ax2.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-l2, vmax=l2)
    for i in range(len(NETS)):
        for j in range(7):
            ax2.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(M[i, j]) > 0.6 * l2 else "#191919")
    ax2.set_yticks(range(len(NETS)), [NETL[k] for k in NETS], fontsize=8); ax2.set_xticks(range(7), [f"τ+{l}" if l else "τ" for l in range(7)])
    ax2.set_title("Mean pattern per network and second", loc="left", fontsize=10)
    fig.suptitle("Model A (fMRI only, 215 Schaefer parcels): what each input does when the model detects a play", x=0.02, ha="left", fontsize=13)
    fig.savefig(FIG / "dd_A_inputs.png", dpi=140); plt.close(fig)
    top = np.argsort(np.abs(A).max(0))[::-1][:12]
    out["A"] = dict(config=cfgA, target=tgA, C=1e-3, inputs=1505, n_parcels=215, seconds=7,
                    top_parcels=[(names[i], int(np.argmax(np.abs(A[:, i]))), round(float(A[np.argmax(np.abs(A[:, i])), i]), 3)) for i in top],
                    network_by_second={k: [round(float(v), 3) for v in M[i]] for i, k in enumerate(NETS)},
                    stability=float(min(np.corrcoef(fA["a"], GF.fit_one(mA, None, 1e-3, [g for g in D.GAMES if g != t], tg)["a"])[0, 1] for t in D.GAMES)))
    RA = heldout(cfgA, tgA, "fmri", "all", "best")
    evA = G.EVAL["all"]
    v, med = pick_viewer(RA, 2, evA)
    fig, axes = plt.subplots(2, 1, figsize=(15, 7.5), facecolor="white", gridspec_kw=dict(height_ratios=[1.3, 1], hspace=0.55))
    example_clip(axes[0], RA, 2, v, 0.418, f"Held-out example: game 2, a median viewer (#{v + 1}, its AP {med:.2f}).\nGrey bands = every play's window [t−2, t+5]; "
                 f"red = big swings; dashed line = threshold (top 41.8% of seconds); ticks on top = flagged seconds")
    axes[0].set_xlabel("second of the clip")
    lags, mb, sb, nb = event_locked(RA, TC.event_times("main"))
    small = {g: np.array([e for e in TC.event_times("all")[g] if e not in set(TC.event_times("main")[g])]) for g in D.GAMES}
    _, ms, ss, ns = event_locked(RA, small)
    ax = axes[1]
    for mu, se, col, lab in ((mb, sb, RED, f"big swings ({nb} events × 14 viewers)"), (ms, ss, GREY, f"other plays ({ns} × 14)")):
        ax.plot(lags, mu, color=col, lw=2, label=lab); ax.fill_between(lags, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.2)
    ax.axvspan(-2, 5, color=BLUE, alpha=0.06); ax.axhline(1 - 0.418, color="#191919", ls="--", lw=1)
    ax.set_xlabel("seconds from the play (0 = the win-probability change)"); ax.set_ylabel("mean score (held out)")
    ax.set_title("Average held-out score around plays: it rises for every play, big or small (it detects plays, not their size)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.savefig(FIG / "dd_A_behaviour.png", dpi=140); plt.close(fig)

    # ------------------------------------------------------------------ Model B
    cfgB, tgB = "logreg-pupil_a0r4__logreg-corrca_gm12_K1-2-3-5_a0r6", "all_gauss"
    mP = G.Pupil(0, 4); mP.arch = "logreg"
    mC = G.Corr((5,)); mC.arch = "logreg"
    fP = GF.fit_one(mP, None, 1e-6, D.GAMES, tg)
    fC = GF.fit_one(mC, 5, 0.1, D.GAMES, tg)
    st = fC["st"]
    coords = np.load(f"{GM_DIR}/gm12_coords.npy")
    Af = st["A"][:, :5]
    fig = plt.figure(figsize=(15, 13), facecolor="white")
    gs = fig.add_gridspec(5, 4, width_ratios=[1, 1, 1, 1.25], hspace=0.45, wspace=0.25, left=0.05, right=0.98, top=0.91, bottom=0.04)
    CP = fC["a"].reshape(7, 5)
    for k in range(5):
        a = Af[:, k] / np.abs(Af[:, k]).max()
        if (a * np.sign(np.sum(a))).sum() < 0:
            a = -a
        for j, (i0, i1, lab) in enumerate(((0, 1, "axial (x, y)"), (1, 2, "sagittal (y, z)"), (0, 2, "coronal (x, z)"))):
            ax = fig.add_subplot(gs[k, j])
            o = np.argsort(np.abs(a))
            ax.scatter(coords[o, i0], coords[o, i1], c=a[o], cmap="RdBu_r", vmin=-1, vmax=1, s=10, linewidths=0)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if k == 0:
                ax.set_title(lab, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"component {k + 1}\nISC {st['rho'][k]:.2f}", fontsize=9)
        ax = fig.add_subplot(gs[k, 3])
        sgn = 1 if (Af[:, k] / np.abs(Af[:, k]).max()).sum() >= 0 else -1
        ax.bar(range(7), CP[:, k] * sgn, color=[BLUE if v > 0 else ORANGE for v in CP[:, k] * sgn])
        ax.axhline(0, color="#ccc"); ax.set_ylim(-1.05, 1.05)
        ax.set_xticks(range(7), [f"τ+{l}" if l else "τ" for l in range(7)], fontsize=8)
        if k == 0:
            ax.set_title("how the detector reads it, by second\n(activation pattern; + = higher when it says 'swing')", fontsize=9)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    fig.suptitle("Model B, fMRI member: the 5 shared components (CorrCA on 938 grey-matter cubes, fitted on all 9 clips).\nMaps: forward pattern "
                 "(red/blue = cubes that rise/fall with the component; sign set so the component's sum is positive)", x=0.02, ha="left", fontsize=11)
    fig.savefig(FIG / "dd_B_components.png", dpi=140); plt.close(fig)
    P = fP["a"]
    out["B"] = dict(config=cfgB, target=tgB, pupil_C=1e-6, fmri_C=0.1, K=5, alpha=0.25, pupil_inputs=int(fP["d"]), fmri_inputs=int(fC["d"]),
                    rho=[round(float(r), 3) for r in st["rho"][:5]], component_by_second=CP.round(3).tolist(),
                    pupil_pattern=dict(level=round(float(P[0]), 3), chunks=P[1:].reshape(5, 3).round(3).tolist()))
    RB = heldout(cfgB, tgB, "late", "main", "best")
    evB = G.EVAL["main"]
    v, med = pick_viewer(RB, 6, evB)
    fig, axes = plt.subplots(2, 1, figsize=(15, 7.5), facecolor="white", gridspec_kw=dict(height_ratios=[1.3, 1], hspace=0.55))
    example_clip(axes[0], RB, 6, v, 0.259, f"Held-out example: game 6 (7 big swings), a median viewer (#{v + 1}, its AP {med:.2f}).\nRed bands = big swings' windows; "
                 f"grey = other plays; dashed = threshold (top 25.9% of seconds); ticks = flagged seconds")
    axes[0].set_xlabel("second of the clip")
    lags, mb, sb, nb = event_locked(RB, TC.event_times("main"))
    _, ms, ss, ns = event_locked(RB, small)
    ax = axes[1]
    for mu, se, col, lab in ((mb, sb, RED, f"big swings ({nb} events × 14 viewers)"), (ms, ss, GREY, f"other plays ({ns} × 14)")):
        ax.plot(lags, mu, color=col, lw=2, label=lab); ax.fill_between(lags, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.2)
    ax.axvspan(-2, 5, color=BLUE, alpha=0.06); ax.axhline(1 - 0.259, color="#191919", ls="--", lw=1)
    ax.set_xlabel("seconds from the play (0 = the win-probability change)"); ax.set_ylabel("mean score (held out)")
    ax.set_title("Average held-out score around plays: big swings drive it higher than ordinary plays", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.savefig(FIG / "dd_B_behaviour.png", dpi=140); plt.close(fig)
    out["event_locked_peak"] = dict(A_big=float(event_locked(RA, TC.event_times("main"))[1].max()), A_other=float(event_locked(RA, small)[1].max()),
                                    B_big=float(mb.max()), B_other=float(ms.max()))
    (R / "deep_dive.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, default=float)[:3000])


if __name__ == "__main__":
    main()
