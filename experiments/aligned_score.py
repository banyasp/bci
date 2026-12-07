"""Score the aligned-target retrains (experiments/aligned_run.py) under the per-second rule, test AND validation,
next to the same models trained on the previous symmetric target.

    python -m experiments.aligned_score       # -> results/aligned/scores.csv

Per-second rule as experiments/rule_perseconds.py (40 big swings, acceptance window [t-2, t+5]). Validation =
the inner-loop predictions (each outer fold's 4 rotating validation pairs, pooled), the curve used for choosing.
"Previous target" rows: symmetric |tau - t_e| <= 3 Gaussian; raw pupil (results/pupil_raw) where available, else the
stored results/stable, results/rep or results/combo predictions.
"""
import numpy as np
import pandas as pd

from . import data as D
from . import nested as N
from . import rule_perseconds as RP

R = D.REPO / "results"
MODELS = [  # label, stored name, previous-target (dir, name) for "main" and "all" training events
    ("pupil + Schaefer", "late_logreg_pupil+schaefer215_a0r6_gauss3__locked",
     {"main": ("tgt", "late_schaefer215_hard-main__locked_1e-05_1e-06_0.5__sel-locked"),
      "all": ("pupil_raw", "late_logreg_pupil+schaefer215_a0r6_gauss3__locked_everyplay")}),
    ("pupil + HO (headline)", "late_logreg_pupil+ho69_a0r6_gauss3__locked",
     {"main": ("pupil_raw", "late_logreg_pupil+ho69_a0r6_gauss3__locked")}),
    ("pupil only", "pupil_logreg_pupil_a0r6_gauss3__locked", {"main": ("pupil_raw", "pupil_logreg_pupil_a0r6_gauss3__locked")}),
    ("fMRI HO", "fmri_logreg_ho69_a0r6_gauss3__locked", {"main": ("stable", "fmri_logreg_ho69_a0r6_gauss3__locked")}),
    ("fMRI voxel CorrCA", "corrcagm_gm12__locked",
     {"main": ("rep", "corrcagm_gm12_a0r6__locked"), "all": ("combo", "corrcagm_gm12__everyplay_locked")}),
    ("pupil + voxel CorrCA", "late_pupil+corrcagm_gm12__locked",
     {"main": ("rep", "late_pupil+corrcagm_gm12_a0r6__locked"), "all": ("combo", "late_pupil+corrcagm_gm12__everyplay_locked")}),
    ("14-viewer avg pupil", "pupil_logreg_group_pupil_a0r6_gauss3__locked",
     {"main": ("pupil_raw", "pupil_logreg_group_pupil_a0r6_gauss3__locked")}),
    ("14-viewer avg pupil + HO", "late_logreg_group_pupil+ho69_a0r6_gauss3__locked",
     {"main": ("pupil_raw", "late_logreg_group_pupil+ho69_a0r6_gauss3__locked")}),
]


def load_pair(d, name):
    test = RP.load(d, name, 0) if (R / d / "preds" / f"{name}_seed0.npz").exists() else None
    vp = R / d / "preds" / f"{name}_val.npz"
    val = None
    if vp.exists():
        v = np.load(vp, allow_pickle=True)
        ids = v["ids"]
        val = [(int(ids[i][1]), v[f"rate_{i}"].astype(float)) for i in range(len(ids))]
    return test, val


def score(preds):
    if preds is None:
        return np.nan, np.nan, np.nan
    c = RP.curves_perseconds(preds)
    p50, f50 = RP.at_r50(c, "fp_per_min")
    return N.event_ap(c), p50, f50


def main():
    rows = []
    for label, name, prev in MODELS:
        for ev in ("main", "all"):
            cands = [(f"aligned, {w}", f"aligned/{ev}_{w}", name) for w in ("gauss", "flat")]
            if ev in prev:
                cands.insert(0, ("previous (symmetric +-3 s, gauss)", *prev[ev]))
            for tlabel, d, nm in cands:
                test, val = load_pair(d, nm)
                if test is None:
                    continue
                (ta, tp, tf), (va, _, _) = score(test), score(val)
                rows.append(dict(model=label, train_events=ev, target=tlabel, test_ap=ta, val_ap=va, test_prec_r50=tp,
                                 test_fp_s_per_min_r50=tf, dir=d, name=nm))
                print(f"{label:<26} {ev:<4} {tlabel:<36} test {ta:.3f} | val {va:.3f} | P@R50 {tp:.3f}, FP s/min {tf:.2f}",
                      flush=True)
    pd.DataFrame(rows).to_csv(R / "aligned" / "scores.csv", index=False)


if __name__ == "__main__":
    main()
