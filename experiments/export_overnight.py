"""Overnight (5-6 Dec) models and scoring variants for the fMRI explorer's frontier (called from export_fmri.py).

Adds, for models whose test AND validation predictions are stored:
  - model rows + curves for the overnight models (every-play target, voxel shared component, their combination,
    output shifts chosen on validation), all locked settings;
  - "onset" curves (alarm only on threshold crossings; experiments/onset_rule.py) next to the main and chunk rules,
    for these models, the protocol-v2 rows in results/stable, random alarms and the time-only baseline;
  - the leak-free time-only baseline (clock2: logistic regression on t and t/T, results/tgt) as a reference curve.
Output shift d: the output credited to second T is the model's output for T - d (the physical alarm time is
unchanged; see the overnight report, section 6). Shifted streams start with d seconds of "no alarm".
"""
import json

import numpy as np

from . import data as D
from . import nested as N
from . import onset_rule as O

R = D.REPO / "results"

# config, directory, stored name, shift d, label, family
OVERNIGHT = [
    ("ovn_everyplay", "stable", "late_logreg_pupil+schaefer215_a0r6_gauss3__locked_everyplay", 0,
     "Logistic regression · pupil + fMRI, two models mixed, 215 Schaefer parcels · trained on every play · locked", "pupil + fMRI"),
    ("ovn_everyplay_d3", "stable", "late_logreg_pupil+schaefer215_a0r6_gauss3__locked_everyplay", 3,
     "Logistic regression · pupil + fMRI, two models mixed, 215 Schaefer parcels · trained on every play · locked · output shifted 3 s",
     "pupil + fMRI"),
    ("ovn_headline_d2", "stable", "late_logreg_pupil+ho69_a0r6_gauss3__locked", 2,
     "Logistic regression · pupil + fMRI, two models mixed, 63 Harvard-Oxford regions · locked · output shifted 2 s", "pupil + fMRI"),
    ("ovn_corrca", "rep", "late_pupil+corrcagm_gm12_a0r6__locked", 0,
     "Logistic regression · pupil + fMRI shared component (CorrCA K=1, 12 mm cubes), two models mixed · locked", "pupil + fMRI"),
    ("ovn_corrca_d1", "rep", "late_pupil+corrcagm_gm12_a0r6__locked", 1,
     "Logistic regression · pupil + fMRI shared component (CorrCA K=1, 12 mm cubes), two models mixed · locked · output shifted 1 s",
     "pupil + fMRI"),
    ("ovn_corrca_fmri", "rep", "corrcagm_gm12_a0r6__locked", 0,
     "Logistic regression · fMRI shared component (CorrCA K=1, 12 mm cubes) · locked", "fMRI"),
    ("ovn_combo", "combo", "late_pupil+corrcagm_gm12__everyplay_locked", 0,
     "Logistic regression · pupil + fMRI shared component, two models mixed · trained on every play · locked", "pupil + fMRI"),
    ("ovn_combo_d1", "combo", "late_pupil+corrcagm_gm12__everyplay_locked", 1,
     "Logistic regression · pupil + fMRI shared component, two models mixed · trained on every play · locked · output shifted 1 s",
     "pupil + fMRI"),
]
TIME_ONLY = ("timeonly", "tgt", "clock2_hard-main__sel-main")


def load(dirname, name):
    z = np.load(R / dirname / "preds" / f"{name}_seed0.npz")
    test = [(int(g), -z[f"score_{i}"]) for i, g in enumerate(z["games"])]
    v = np.load(R / dirname / "preds" / f"{name}_val.npz", allow_pickle=True)
    ids = v["ids"]
    val = [(int(ids[i][1]), v[f"rate_{i}"].astype(float)) for i in range(len(ids))]
    return test, val


def shift(preds, d):
    return [(g, np.r_[np.ones(d), r[:-d]]) if d else (g, r) for g, r in preds]


def curves_all(preds, win):
    """Main + chunk keys from nested.curves, plus *_onset keys under the onset rule."""
    c = N.curves(preds, win)
    N.alarm_onsets = O.onset_alarms
    try:
        co = N.curves(preds, win)
    finally:
        N.alarm_onsets = O._MAIN
    c.update({f"{k}_onset": co[k] for k in ("recall", "precision", "fa_min")})
    return c


def _r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def at_r50(c):
    ok = [(p, fa) for r, p, fa in zip(c["recall"], c["precision"], c["fa_min"]) if r is not None and p is not None and r >= 0.5]
    return max(ok) if ok else (np.nan, np.nan)


def overnight():
    """(model rows, curve rows) for the overnight models and the time-only reference."""
    mrows, crows = [], []
    for cfg, d, name, k, lab, fam in OVERNIGHT:
        test, val = load(d, name)
        test, val = shift(test, k), shift(val, k)
        cv = {w: {"test": curves_all(test, win), "val": curves_all(val, win)} for w, win in N.WINS.items()}
        p50, fa50 = at_r50(cv["det"]["test"])
        mrows.append(dict(config=cfg, label=lab, family=fam, model="logreg", p_a=0, p_r=6, latency_s=6 - k,
                          window_type="semi-causal", hp_by_fold="locked (same setting in all 9 folds)",
                          det_event_ap=_r3(N.event_ap(cv["det"]["test"])), det_event_ap_val=_r3(N.event_ap(cv["det"]["val"])),
                          ant_event_ap=_r3(N.event_ap(cv["ant"]["test"])),
                          det_event_ap_chunk=_r3(N.event_ap(cv["det"]["test"], "_chunk")),
                          det_event_ap_onset=_r3(N.event_ap(cv["det"]["test"], "_onset")),
                          prec_at_r50=_r3(p50), fa_at_r50=_r3(fa50), uses_video=False, multi_viewer=False,
                          source="overnight", stability=1.0, stable=True, protocol="v2 locked (overnight)", superseded_by=None))
        for w in N.WINS:
            for split in ("val", "test"):
                crows.append(dict(key=f"{cfg}|{w}|{split}", config=cfg, source="overnight", scoring=w, split=split,
                                  **{kk: json.dumps(v) for kk, v in cv[w][split].items()}))
        print("overnight", cfg, mrows[-1]["det_event_ap"], mrows[-1]["det_event_ap_val"], mrows[-1]["det_event_ap_onset"], flush=True)
    cfg, d, name = TIME_ONLY
    test, val = load(d, name)
    for w, win in N.WINS.items():
        for split, P in (("val", val), ("test", test)):
            crows.append(dict(key=f"{cfg}|{w}|{split}", config=cfg, source="reference", scoring=w, split=split,
                              **{kk: json.dumps(v) for kk, v in curves_all(P, win).items()}))
    return mrows, crows


def onset_for(dirname, name):
    """{(win, split): {recall_onset, precision_onset, fa_min_onset}} for a stored model, or None if preds are missing."""
    try:
        test, val = load(dirname, name)
    except FileNotFoundError:
        return None
    out = {}
    N.alarm_onsets = O.onset_alarms
    try:
        for w, win in N.WINS.items():
            for split, P in (("val", val), ("test", test)):
                co = N.curves(P, win)
                out[w, split] = {f"{k}_onset": json.dumps(co[k]) for k in ("recall", "precision", "fa_min")}
    finally:
        N.alarm_onsets = O._MAIN
    return out


def random_onset(n_viewers=14):
    rng = np.random.default_rng(0)
    preds = [(g, rng.uniform(size=D.T[g])) for g in D.GAMES for _ in range(n_viewers)]
    N.alarm_onsets = O.onset_alarms
    try:
        return {w: {f"{k}_onset": json.dumps(v) for k, v in N.curves(preds, win).items() if k in ("recall", "precision", "fa_min")}
                for w, win in N.WINS.items()}
    finally:
        N.alarm_onsets = O._MAIN
