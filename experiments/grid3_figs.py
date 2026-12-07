"""Interpretation figures for the grid3 category winners (one PNG per test set x category).

    python -m experiments.grid3_figs      # after grid3_final -> figures/final_<eval>_<category>.png

Each figure shows the winner's member activation patterns (cov(standardized input, score), scaled to max |1|):
pupil = level vs previous 30 s + [peak, slope, area] per 1 s chunk; fMRI = per Yeo-7 network and second (Schaefer),
the strongest regions by second (Harvard-Oxford, top-k), or the component time profile (CorrCA); plus the model's
test / validation AP, rule, fold stability and the pattern's stability across fold refits.
"""
import glob
import json

import matplotlib.pyplot as plt
import numpy as np

from . import data as D

R = D.REPO / "results" / "grid3" / "final"
FEAT_COL = ("#257de0", "#f47230", "#00b894")


def secs_lab(s):
    return "τ" if s == 0 else f"τ{'+' if s > 0 else '−'}{abs(s)}"


def draw_member(ax, L, title):
    if L["kind"] == "pupil":
        x = L["chunk_seconds"]
        ch = np.array(L["chunks"])
        for j, f in enumerate(L["features"]):
            ax.plot(x, ch[:, j], marker="o", color=FEAT_COL[j], lw=2, label=f"1 s chunk {f}")
        ax.scatter([0], [L["level"]], marker="D", s=60, color="#191919", zorder=3, label="level at τ vs previous 30 s")
        ax.axhline(0, color="#ddd")
        ax.set_xticks(x, [secs_lab(s) for s in x])
        ax.legend(frameon=False, fontsize=7)
    elif L["kind"] == "regions":
        x = L["seconds"]
        if L.get("network_by_second"):
            labs = list(L["network_by_second"]); M = np.array([[np.nan if v is None else v for v in L["network_by_second"][k]] for k in labs])
        else:
            P = np.array(L["pattern"]); peak = np.abs(P).max(0); o = np.argsort(peak)[::-1][:12]
            labs = [L["regions"][j].replace("cort_", "").replace("sub_", "") for j in o]; M = P[:, o].T
        lim = np.nanmax(np.abs(M)) or 1
        ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_yticks(range(len(labs)), [l[:28] for l in labs], fontsize=7)
        ax.set_xticks(range(len(x)), [secs_lab(s) for s in x])
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]) and M.shape[0] <= 12:
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=6.5, color="white" if abs(M[i, j]) > 0.6 * lim else "#191919")
    elif L["kind"] == "components":
        x = L["seconds"]; P = np.array(L["pattern"])
        for k in range(P.shape[1]):
            ax.plot(x, P[:, k], marker="o", lw=2, label=f"component {k + 1} (ISC {L['rho'][k]:.2f})")
        ax.axhline(0, color="#ddd"); ax.set_xticks(x, [secs_lab(s) for s in x]); ax.legend(frameon=False, fontsize=7)
    ax.set_title(title, loc="left", fontsize=10)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)


def main():
    for f in sorted(glob.glob(str(R / "*.json"))):
        d = json.load(open(f))
        mem = d.get("members", {})
        if not mem:
            continue
        fig, axes = plt.subplots(1, len(mem), figsize=(6.5 * len(mem), 4.6), facecolor="white", squeeze=False)
        for ax, (slot, m) in zip(axes[0], sorted(mem.items(), key=lambda kv: kv[0] != "p")):
            draw_member(ax, m["layout"], f"{'Pupil' if slot == 'p' else 'fMRI'} member · {m['arch']} on {m['name']} · {m['dims']} inputs · "
                                         f"C = {m['C']:g}\nstability ({m.get('stability_kind', 'r across fold refits')}) ≥ {min(m['stability']):.2f}")
        ev = "40 big swings" if d["eval"] == "main" else "all 260 plays"
        fig.suptitle(f"{d['category']} ({ev}): {d['config']} · {d['family']} · {d['target']} · rule {d.get('rule', '')}\n"
                     f"test AP {d['test_ap']:.3f} (validation {d['val_ap']:.3f})" + (f" · α = {d['alpha']:.2f}" if "alpha" in d else ""),
                     x=0.01, ha="left", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        out = D.REPO / "figures" / f"final_{d['eval']}_{d['category'].replace(' ', '_').replace('+', 'plus')}.png"
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print("saved", out.name)


if __name__ == "__main__":
    main()
