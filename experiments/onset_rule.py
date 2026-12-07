"""Sensitivity of the headline comparison to the alarm rule: does a detector beat the time-only baseline when a score
that simply stays high cannot re-alarm?

    python -m experiments.onset_rule score                      # both rules, all MODELS -> results/stable/onset_rule.csv
    python -m experiments.onset_rule boot A@dir B@dir [...]     # paired bootstrap under the onset rule

Rules (both use the -2..+5 s detection window and the same alert-rate thresholds; only the alarm times differ):
  main  (nested.alarm_onsets): alarm at a flagged second, 10 s silence, then alarm again at the next flagged second.
        A score that stays above threshold re-alarms every 10 s.
  onset (this file): alarm only where the output CROSSES the threshold (flagged now, not flagged the second before),
        with the same 10 s silence after each alarm. A score that stays above threshold alarms once per run.
The time-only baseline (clock2: logistic regression on t and t/T, results/tgt) is a monotone ramp through each clip,
so under "onset" it alarms about once per clip per threshold, and its advantage from re-alarming late in games goes.
"""
import sys

import numpy as np
import pandas as pd

from . import data as D
from . import nested as N
from . import paired_v2 as PV
from .pupil2 import load_preds

MODELS = [
    ("random alarms", None, None),
    ("time only (t, t/T), trained on big swings", "clock2_hard-main__sel-main", "results/tgt"),
    ("time only (t, t/T), trained on field goals", "clock2_hard-fg__sel-main", "results/tgt"),
    ("pupil, locked", "pupil_logreg_pupil_a0r6_gauss3__locked", "results/stable"),
    ("fMRI HO, locked", "fmri_logreg_ho69_a0r6_gauss3__locked", "results/stable"),
    ("pupil + HO mixed, locked (headline)", "late_logreg_pupil+ho69_a0r6_gauss3__locked", "results/stable"),
    ("pupil + Schaefer mixed, every-play target, locked", "late_schaefer215_hard-all__locked_1e-05_0.0001_0.25__sel-locked", "results/tgt"),
    ("pupil + voxel CorrCA mixed, locked", "late_pupil+corrcagm_gm12_a0r6__locked", "results/rep"),
    ("14-viewer average pupil, locked", "pupil_logreg_group_pupil_a0r6_gauss3__locked", "results/stable"),
]
_MAIN = N.alarm_onsets


def onset_alarms(on, refr=N.REFRACTORY_S):
    on = np.asarray(on, bool)
    edge = on & ~np.r_[False, on[:-1]]
    return _MAIN(edge, refr)


def score(preds):
    out = {}
    for rule, fn in (("main", _MAIN), ("onset", onset_alarms)):
        N.alarm_onsets = fn
        c = N.curves(preds, N.WINS["det"])
        ok = [(p, fa) for r, p, fa in zip(c["recall"], c["precision"], c["fa_min"]) if r is not None and p is not None and r >= 0.5]
        p50, fa50 = max(ok) if ok else (np.nan, np.nan)
        out[rule] = (N.event_ap(c), p50, fa50)
    N.alarm_onsets = _MAIN
    return out


def main_score():
    rows = []
    ref = load_preds(MODELS[1][1], MODELS[1][2])
    for label, name, d in MODELS:
        if name is None:            # random alarms: iid uniform alert rates on the same viewer x game streams, 5 seeds
            res = []
            for s in range(5):                      # independent draws for every viewer x game stream
                rng = np.random.default_rng(100 + s)
                res.append(score([(g, rng.uniform(size=len(r))) for (g, _), r in sorted(ref.items())]))
            r = {k: tuple(np.mean([x[k][i] for x in res]) for i in range(3)) for k in ("main", "onset")}
        else:
            P = load_preds(name, d)
            r = score([(g, -P[g, s]) for g, s in sorted(P)])
        row = dict(model=label, name=name or "random")
        for k in ("main", "onset"):
            row.update({f"{k}_event_ap": r[k][0], f"{k}_prec_at_r50": r[k][1], f"{k}_fa_at_r50": r[k][2]})
        rows.append(row)
        print(f"{label:<55} main {r['main'][0]:.3f} (P {r['main'][1]:.2f}, FA {r['main'][2]:.2f}) | "
              f"onset {r['onset'][0]:.3f} (P {r['onset'][1]:.2f}, FA {r['onset'][2]:.2f})", flush=True)
    pd.DataFrame(rows).to_csv(D.REPO / "results/stable/onset_rule.csv", index=False)


def main_boot(args):
    N.alarm_onsets = onset_alarms
    for i in range(0, len(args), 2):
        (A, dA), (B, dB) = [x.split("@") for x in args[i:i + 2]]
        r = PV.boot(A, "results/" + dA, B, "results/" + dB)
        print(f"[onset rule] {A} ({r['A']:.3f}) - {B} ({r['B']:.3f}) = {r['diff']:+.3f} | games 95% [{r['game'][0]:+.3f}, "
              f"{r['game'][1]:+.3f}] P<=0 {r['game'][2]:.3f} | viewers 95% [{r['viewer'][0]:+.3f}, {r['viewer'][1]:+.3f}] "
              f"P<=0 {r['viewer'][2]:.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        main_score()
    else:
        main_boot(sys.argv[2:])
