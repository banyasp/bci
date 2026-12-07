"""Retrain the key models with the training target ALIGNED to the scoring window (Peter, 2026-12-06).

    python -m experiments.aligned_run                  # all 4 variants -> results/aligned/<events>_<weights>/
    python -m experiments.aligned_run all_gauss        # one variant

Target for second tau (one per viewer x game stream), event set S with times t_e:
    y(tau) = 1  if  t_e - 2 <= tau <= t_e + 5  for some e in S   (the scoring acceptance window [t - d_a, t + d_r],
                                                                  d_a = 2, d_r = 5, cut at the clip edges)
    y(tau) = 0  otherwise
    sample weight w(tau) = max over those e of g(tau - t_e) if y = 1, else 1, with
        weights "gauss": g(d) = exp(-d^2 / (2 * 1.5^2))   (1 at the event second, 0.41 at d = +-2, 0.004 at d = +5)
        weights "flat":  g(d) = 1
    then classes rebalanced (positive weights scaled so positives and negatives carry equal total weight; windowed.balance)
    and the weights enter each model's loss as per-sample weights (logistic regression: sample_weight).
Event sets ("events"): "main" = the 40 big swings (|dWP| >= 0.10); "all" = all 260 win-probability updates
("every-play"). Scoring is identical for every variant: the 40 big swings, per-second rule (experiments/rule_perseconds).
Previous target (for comparison): positives |tau - t_e| <= 3 (symmetric), same Gaussian, so [t-3, t+3] was trained
but scoring used [t-2, t+5].

Settings are LOCKED at each model's previous locked choice (no re-selection under the new targets; flagged in
README.md):  pupil C 1e-5; fMRI HO C 1e-5; pupil+HO (1e-5, 1e-5, 0.5); group pupil 1e-5; group pupil+HO as
results/stable; pupil+Schaefer (1e-5, 1e-6, 0.5) for "main" and (1e-5, 1e-4, 0.25) for "all" (the targets
stream's locked choices); voxel CorrCA K = 1, C 1e-5, mixed with pupil (C 1e-5) at alpha 0.5.
"""
import json
import sys

import numpy as np
import pandas as pd

from . import data as D
from . import fusion as FU
from . import rep_core as RC
from . import rep_fuse as RF
from . import rep_reps as RR
from . import stable as ST
from . import tgt_common as TC

D_A, D_R, SIGMA = 2, 5, 1.5
BASE = D.REPO / "results" / "aligned"
VARIANTS = ["all_gauss", "all_flat", "main_gauss", "main_flat"]


def aligned_targets(events, weights):
    times = TC.event_times(events)
    out = {}
    for g in D.GAMES:
        Tg = D.T[g]
        pw = np.zeros(Tg)
        for e in times[g]:
            for d in range(-D_A, D_R + 1):
                t = e + d
                if 0 <= t < Tg:
                    pw[t] = max(pw[t], np.exp(-d ** 2 / (2 * SIGMA ** 2)) if weights == "gauss" else 1.0)
        y = (pw > 0).astype(np.int8)
        out[g] = (y, np.where(y == 1, pw, 1.0))
    return out


def run_variant(v):
    events, weights = v.split("_")
    out = BASE / v
    out.mkdir(parents=True, exist_ok=True)
    tg = aligned_targets(events, weights)
    locked = pd.read_csv(D.REPO / "results/stable/rows_locked.csv").set_index("base")
    lk = lambda nm: (lambda h: tuple(h) if isinstance(h, list) else h)(json.loads(locked.loc[nm, "modal_setting"]))
    schaefer = (1e-5, 1e-4, 0.25) if events == "all" else (1e-5, 1e-6, 0.5)
    fusion_models = [("late_logreg_pupil+schaefer215_a0r6_gauss3", schaefer),
                     ("late_logreg_pupil+ho69_a0r6_gauss3", lk("late_logreg_pupil+ho69_a0r6_gauss3")),
                     ("pupil_logreg_pupil_a0r6_gauss3", lk("pupil_logreg_pupil_a0r6_gauss3")),
                     ("fmri_logreg_ho69_a0r6_gauss3", lk("fmri_logreg_ho69_a0r6_gauss3")),
                     ("pupil_logreg_group_pupil_a0r6_gauss3", lk("pupil_logreg_group_pupil_a0r6_gauss3")),
                     ("late_logreg_group_pupil+ho69_a0r6_gauss3", lk("late_logreg_group_pupil+ho69_a0r6_gauss3"))]
    ST.OUT = out
    ST.W.targets = lambda g, **kw: tg[g]
    cfgs = {c["name"]: c for c in FU.configs()}
    rows = []
    for nm, h in fusion_models:
        if isinstance(h, tuple):
            FU.C_PUP, FU.C_LIN = (h[0],), (h[1],)
        r = ST.refit(cfgs[nm], [h] * 9, "locked")
        rows.append(r)
        print(f"[{v}] {nm}: done ({r['minutes']} min)", flush=True)
        pd.DataFrame(rows).to_csv(out / "rows.csv", index=False)
    # voxel shared component (representation harness), same targets
    for mod in (RC, RF, RR):
        if hasattr(mod, "TGT"):
            mod.TGT.clear()
            mod.TGT.update(tg)
    RC.OUT = RF.OUT = out
    RC.run(RR.Pupil(), "pupil__locked", (1e-5,), rules=("1se",), desc=f"pupil, aligned {v}, C=1e-5 locked")
    RC.run(RR.CorrCA("gm12", Ks=(1,)), "corrcagm_gm12__locked", (1e-5,), rules=("1se",),
           desc=f"gm12 CorrCA K=1, aligned {v}, C=1e-5 locked")
    RF.fuse("pupil__locked", "corrcagm_gm12__locked", out_name="late_pupil+corrcagm_gm12__locked", alphas=(0.5,))
    print(f"[{v}] CorrCA models: done", flush=True)


def main():
    for v in (sys.argv[1:] or VARIANTS):
        run_variant(v)


if __name__ == "__main__":
    main()
