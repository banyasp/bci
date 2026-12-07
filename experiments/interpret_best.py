"""What the best detector responds to: the late pupil + Schaefer model fitted on all 9 games, read as activation patterns.

    python -m experiments.interpret_best all_gauss      # target variant as experiments/aligned_run.py
        -> results/aligned/interpret_<variant>.json, figures/interpret_best_<variant>.png

Model: two weighted logistic regressions (StandardScaler then L2 logistic regression), one per input block, fitted on
all 126 viewer x game streams with the aligned target (experiments/aligned_run.aligned_targets) and the locked setting
(C_pupil, C_fMRI, alpha); output = alpha * pct(pupil) + (1 - alpha) * pct(fMRI).
fMRI input for second tau: 215 Schaefer parcels at tau, tau+1, ..., tau+6 (column order lag-major: lag 0 all parcels,
lag 1 all parcels, ...). Pupil input: [pupil level at tau vs previous 30 s] + [peak, slope, area] of each 1 s chunk at
tau-2 ... tau+4 (lag-major).
Readout: weights of a linear model are not a map of where the signal is (they also cancel noise). The ACTIVATION
PATTERN a = Cov(z) w = cov(z_j, decision score) (Haufe et al. 2014, NeuroImage 87:96-110), computed on standardized
inputs z over all training seconds, says how each input moves when the model's output rises. Reported per parcel x
lag, averaged per Yeo-7 network (Schaefer names "LH_<network>_<k>"; "sub_*" = 15 subcortical regions), and its
stability across the 9 outer-fold refits (Pearson r of each fold's pattern with the all-games pattern).
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from . import data as D
from . import fusion as FU
from . import aligned_run as AR
from . import windowed as W
from . import wmodels as WM

NAME = "late_logreg_pupil+schaefer215_a0r6_gauss3"
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Subcortical"]
NET_LABEL = {"Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention", "SalVentAttn": "Salience / ventral attention",
             "Limbic": "Limbic", "Cont": "Control", "Default": "Default mode", "Subcortical": "Subcortical (15)"}
LAGS = 7


def network(name):
    return "Subcortical" if name.startswith("sub_") else name.split("_")[1]


def fit_member(X, y, w, C):
    m = WM.WLinear("logreg", C_grid=(C,)).fit(X, y, w, X[:50], y[:50])
    Z = m.sc.transform(X)
    s = Z @ m.clf.coef_.ravel()
    a = ((Z - Z.mean(0)) * (s - s.mean())[:, None]).mean(0)           # cov(z_j, score) = Haufe pattern
    return m, a / np.abs(a).max()


def main(variant):
    events, weights = variant.split("_")
    hp = (1e-5, 1e-4, 0.25) if events == "all" else (1e-5, 1e-6, 0.5)
    tg = AR.aligned_targets(events, weights)
    c = {cc["name"]: cc for cc in FU.configs()}[NAME]
    keys, X = FU.inputs(c)
    d_p = FU.pupil_input(keys[0][0], keys[0][1]).shape[1]
    names = [str(n) for n in np.load(D.REPO / "data/fmri_registered/schaefer215/names.npy", allow_pickle=True)]
    R = len(names)

    def fit(games):
        ks = [k for k in keys if k[0] in games]
        Xa = np.concatenate([X[k] for k in ks])
        y = np.concatenate([tg[k[0]][0] for k in ks])
        w = W.balance(y, np.concatenate([tg[k[0]][1] for k in ks]))
        mp, ap = fit_member(Xa[:, :d_p], y, w, hp[0])
        mf, af = fit_member(Xa[:, d_p:], y, w, hp[1])
        return ap, af

    ap, af = fit(D.GAMES)
    fold = [fit([g for g in D.GAMES if g != t]) for t in D.GAMES]
    stab_f = [float(np.corrcoef(af, f[1])[0, 1]) for f in fold]
    stab_p = [float(np.corrcoef(ap, f[0])[0, 1]) for f in fold]
    A = af.reshape(LAGS, R)                                          # lag x parcel
    net = np.array([network(n) for n in names])
    netmat = np.array([[A[l, net == k].mean() for l in range(LAGS)] for k in NETS])
    top = {}
    for l in range(LAGS):
        o = np.argsort(A[l])
        top[f"+{l}"] = {"up": [(names[i], round(float(A[l, i]), 3)) for i in o[::-1][:6]],
                        "down": [(names[i], round(float(A[l, i]), 3)) for i in o[:6]]}
    P = {"level_vs_30s": float(ap[0]), "chunks": ap[1:].reshape(7, 3).round(3).tolist()}   # rows tau-2..tau+4; peak, slope, area
    out = dict(variant=variant, hp=hp, network_by_lag=dict(zip(NETS, netmat.round(3).tolist())), top_parcels=top,
               pupil_pattern=P, stability_fmri_r=stab_f, stability_pupil_r=stab_p,
               note="patterns scaled so the largest |value| in each member is 1")
    (D.REPO / "results/aligned").mkdir(parents=True, exist_ok=True)
    (D.REPO / f"results/aligned/interpret_{variant}.json").write_text(json.dumps(out, indent=1))
    print(f"fMRI pattern stability, fold vs all games: r = {min(stab_f):.3f}..{max(stab_f):.3f}; "
          f"pupil {min(stab_p):.3f}..{max(stab_p):.3f}")
    for k, row in zip(NETS, netmat):
        print(f"{NET_LABEL[k]:<30} " + " ".join(f"{v:+.2f}" for v in row))

    # ---- figure
    fig = plt.figure(figsize=(14, 6.2), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.28, left=0.17, right=0.98, top=0.78, bottom=0.12)
    ax = fig.add_subplot(gs[0])
    lim = np.abs(netmat).max()
    im = ax.imshow(netmat, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(LAGS), [f"τ+{l}" for l in range(LAGS)])
    ax.set_yticks(range(len(NETS)), [NET_LABEL[k] for k in NETS])
    for i in range(len(NETS)):
        for j in range(LAGS):
            ax.text(j, i, f"{netmat[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(netmat[i, j]) > 0.6 * lim else "#191919")
    ax.set_title("fMRI member: mean activation pattern per network and second", loc="left", fontsize=11)
    ax.set_xlabel("second of the input window (the decision is credited to τ)", fontsize=9, color="#666666")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02).set_label("pattern (+ = higher when the model says yes)", fontsize=8)
    ax2 = fig.add_subplot(gs[1])
    ch = np.array(P["chunks"])
    xs = np.arange(-2, 5)
    for j, (lab, col) in enumerate(zip(("peak", "slope", "area"), ("#257de0", "#f47230", "#00b894"))):
        ax2.plot(xs, ch[:, j], marker="o", color=col, linewidth=2, label=f"1 s chunk {lab}")
    ax2.axhline(0, color="#e6e6e6")
    ax2.scatter([0], [P["level_vs_30s"]], marker="D", s=60, color="#191919", zorder=3, label="level at τ vs previous 30 s")
    ax2.set_xticks(xs, [f"τ{x:+d}" if x else "τ" for x in xs])
    ax2.set_title("Pupil member: activation pattern", loc="left", fontsize=11)
    ax2.legend(frameon=False, fontsize=8, loc="best")
    for a_ in (ax2,):
        for s in ("top", "right"):
            a_.spines[s].set_visible(False)
    fig.suptitle(f"What the best detector responds to (pupil + Schaefer, trained on {'every play' if events == 'all' else 'big swings'}, "
                 f"aligned {weights} target, fitted on all 9 games)", x=0.02, ha="left", fontsize=13)
    fig.text(0.02, 0.875, f"Activation patterns (Haufe 2014): how each input moves when the output rises; each member scaled to max |1|.\n"
             f"Stability: each of the 9 outer-fold refits vs the all-games fit, fMRI r = {min(stab_f):.3f}–{max(stab_f):.3f}, pupil r = "
             f"{min(stab_p):.3f}–{max(stab_p):.3f}. Output = {hp[2]:.2f} × pupil percentile + {1 - hp[2]:.2f} × fMRI percentile.",
             fontsize=9, color="#666666", linespacing=1.5)
    fig.savefig(D.REPO / f"figures/interpret_best_{variant}.png", dpi=140)
    print("saved figure")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all_gauss")
