"""Rescore stored test predictions under the per-second rule (Peter, 2026-12-06): no alarm unit, no silence.

    python -m experiments.rule_perseconds      # -> results/stable/rule_perseconds.csv

At alert rate a, second tau of a viewer x game stream is flagged ("YES") when its alert rate r(tau) <= a.
Acceptance window of event e at time t_e: A_e = [t_e - 2, t_e + 5] (seconds, inclusive; cut at the clip edges).
  recall    = TP_ev / (TP_ev + FN_ev), over EVENTS: an event is a TP if >= 1 flagged second lies in A_e.
  precision = TP_s / (TP_s + FP_s), over FLAGGED SECONDS: a flagged second is a TP if it lies in any A_e
              (overlapping windows: counted once), else an FP. A run of YES across A_e is |A_e| TPs.
  fp_per_min = FP_s / minutes watched (all streams pooled).
Event AP = area under the (recall, precision) curve over the 60 alert rates (nested.event_ap: interpolated precision,
step-wise over recall). The main rule (alarm, then 10 s silence) is scored alongside for comparison.
"""
import numpy as np
import pandas as pd

from . import data as D
from . import nested as N
from . import tgt_common as TC

R = D.REPO / "results"
WIN = N.WINS["det"]                                   # (2, 5)
MODELS = [  # label, directory, stored name, output shift (s)
    ("random (iid alert rates)", None, None, 0),
    ("time only (t, t/T)", "tgt", "clock2_hard-main__sel-main", 0),
    ("pupil, locked (raw pupil)", "pupil_raw", "pupil_logreg_pupil_a0r6_gauss3__locked", 0),
    ("fMRI HO, locked", "stable", "fmri_logreg_ho69_a0r6_gauss3__locked", 0),
    ("fMRI voxel CorrCA, locked", "rep", "corrcagm_gm12_a0r6__locked", 0),
    ("pupil + HO, locked (headline, raw pupil)", "pupil_raw", "late_logreg_pupil+ho69_a0r6_gauss3__locked", 0),
    ("pupil + Schaefer, every-play, locked (raw pupil)", "pupil_raw",
     "late_logreg_pupil+schaefer215_a0r6_gauss3__locked_everyplay", 0),
    ("  same, shifted 3 s", "pupil_raw", "late_logreg_pupil+schaefer215_a0r6_gauss3__locked_everyplay", 3),
    ("14-viewer average pupil, locked (raw)", "pupil_raw", "pupil_logreg_group_pupil_a0r6_gauss3__locked", 0),
    ("14-viewer average pupil + HO, locked (raw)", "pupil_raw", "late_logreg_group_pupil+ho69_a0r6_gauss3__locked", 0),
]


def windows(g):
    y = np.zeros(D.T[g], bool)
    for e in D.EVENTS[g]:
        y[max(0, e - WIN[0]): e + WIN[1] + 1] = True
    return y


def curves_perseconds(preds):
    Y = {g: windows(g) for g in D.GAMES}
    mins = sum(len(r) for _, r in preds) / 60
    out = {"recall": [], "precision": [], "fp_per_min": [], "flagged_share": []}
    for a in N.ALERTS:
        hit = n_ev = tp = fp = fl = n = 0
        for g, r in preds:
            on = r <= a
            y = Y[g][:len(on)]
            n_ev += len(D.EVENTS[g])
            hit += sum(bool(on[max(0, e - WIN[0]): e + WIN[1] + 1].any()) for e in D.EVENTS[g])
            tp += int((on & y).sum())
            fp += int((on & ~y).sum())
            fl += int(on.sum())
            n += len(on)
        out["recall"].append(hit / n_ev)
        out["precision"].append(tp / fl if fl else None)
        out["fp_per_min"].append(fp / mins)
        out["flagged_share"].append(fl / n)
    return out


def at_r50(c, fa_key):
    ok = [(p, f) for r, p, f in zip(c["recall"], c["precision"], c[fa_key]) if r is not None and p is not None and r >= 0.5]
    return max(ok) if ok else (np.nan, np.nan)


def load(d, name, shift):
    P = TC.load_preds_file(R / d / "preds" / f"{name}_seed0.npz")
    return [(g, np.r_[np.ones(shift), r[:-shift]] if shift else r) for (g, s), r in sorted(P.items())]


def main():
    ref = load("pupil_raw", MODELS[2][2], 0)
    base = np.mean([windows(g).mean() for g, _ in ref])
    print(f"share of seconds inside an acceptance window (per-second precision of random flags): {base:.3f}")
    rows = []
    for label, d, name, shift in MODELS:
        if d is None:
            cs = []
            for s in range(5):
                rng = np.random.default_rng(100 + s)
                p = [(g, rng.uniform(size=len(r))) for g, r in ref]
                cs.append((curves_perseconds(p), N.curves(p, WIN)))
            ps = np.mean([N.event_ap(a) for a, _ in cs]); pm = np.mean([N.event_ap(b) for _, b in cs])
            p50 = np.mean([at_r50(a, "fp_per_min")[0] for a, _ in cs]); f50 = np.mean([at_r50(a, "fp_per_min")[1] for a, _ in cs])
        else:
            P = load(d, name, shift)
            cps, cm = curves_perseconds(P), N.curves(P, WIN)
            assert np.allclose([x for x in cps["recall"]], [x for x in cm["recall_chunk"]], atol=1e-4)   # same event hits
            ps, pm = N.event_ap(cps), N.event_ap(cm)
            p50, f50 = at_r50(cps, "fp_per_min")
        rows.append(dict(model=label, dir=d, name=name, shift_s=shift, perseconds_event_ap=ps, perseconds_prec_at_r50=p50,
                         perseconds_fp_s_per_min_at_r50=f50, main_rule_event_ap=pm))
        print(f"{label:<52} per-second AP {ps:.3f} | P@R50 {p50:.3f}, FP s/min {f50:.2f} | (main rule AP {pm:.3f})", flush=True)
    pd.DataFrame(rows).to_csv(R / "stable" / "rule_perseconds.csv", index=False)


if __name__ == "__main__":
    main()
