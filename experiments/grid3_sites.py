"""Measurement-cost frontier: event AP against the number of brain regions a model needs (the "clinical" axis).

    python -m experiments.grid3_sites      # after the TOPK phase -> figures/grid3_sites.png, results/grid3/sites.csv

k regions = the fixed-k lightweight configs (experiments/grid3_plan._phase_topk: the k Schaefer parcels most associated
with the training target, chosen inside each training set), 215 = all Schaefer parcels; 0 = pupil only. Nested test
AP under the 'best' rule (C chosen per fold) and the 1-SE rule, for fMRI only and pupil + fMRI, per training target
and test set, with time only and random flags as references.
"""
import json

import matplotlib.pyplot as plt
import pandas as pd

from . import data as D

R = D.REPO / "results" / "grid3"


def main():
    rows = []
    for t in ("main_gauss", "all_gauss"):
        for k in (1, 2, 3, 5, 10, 20, 215):
            cfg = f"logreg-pupil_a0r4__logreg-top_schaefer215_k{k}_a0r6" if k < 215 else "logreg-pupil_a0r4__logreg-schaefer215_a0r6"
            f = R / t / f"{cfg}.json"
            if not f.exists():
                continue
            for r in json.loads(f.read_text())["rows"]:
                if r["rule"] in ("best", "1se"):
                    rows.append(dict(target=t, k=k, family=r["family"], eval=r["eval"], rule=r["rule"], test_ap=r["test_ap"],
                                     val_ap=r["val_ap"], stability=r["stability"]))
    df = pd.DataFrame(rows)
    df.to_csv(R / "sites.csv", index=False)
    best = json.loads((R / "best.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")
    for ax, ev in zip(axes, ("main", "all")):
        for (t, fam), col, ls in ((("all_gauss", "late"), "#257de0", "-"), (("all_gauss", "fmri"), "#f47230", "-"),
                                  (("main_gauss", "late"), "#257de0", "--"), (("main_gauss", "fmri"), "#f47230", "--")):
            s = df[(df.target == t) & (df.family == fam) & (df["eval"] == ev) & (df.rule == "best")].sort_values("k")
            if len(s):
                ax.plot(s.k, s.test_ap, marker="o", color=col, linestyle=ls, linewidth=2,
                        label=f"{'pupil + fMRI' if fam == 'late' else 'fMRI only'}, trained on {'every play' if t.startswith('all') else 'big swings'}")
        p = df[(df.family == "pupil") & (df["eval"] == ev) & (df.rule == "1se") & (df.target == "all_gauss")]
        if len(p):
            ax.axhline(p.test_ap.iloc[0], color="#00b894", linewidth=1.5, label="pupil only (0 regions)")
        ax.axhline(best[ev]["random"]["test_ap"], color="#9c9c9c", linestyle=":", label="random flags")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 3, 5, 10, 20, 215], ["1", "2", "3", "5", "10", "20", "215 (all)"])
        ax.set_xlabel("brain regions measured (Schaefer parcels; k chosen inside each training set)")
        ax.set_ylabel("test event AP (per-second rule)")
        ax.set_title("40 big swings" if ev == "main" else "all 260 plays", loc="left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("How many brain regions does a detector need? (nested test AP, C chosen per fold on validation)", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(D.REPO / "figures" / "grid3_sites.png", dpi=140)
    print(df.pivot_table(index=["target", "family", "eval"], columns="k", values="test_ap", aggfunc="max").round(3).to_string())


if __name__ == "__main__":
    main()
