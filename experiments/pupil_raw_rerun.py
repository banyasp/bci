"""Rerun the key locked models on Dylan's 2026-12-06 pupil arrays (no luminance regression), same settings.

    python -m experiments.pupil_raw_rerun                 # -> results/pupil_raw/{rows.csv, compare.csv, preds/, curves/}
    python -m experiments.pupil_raw_rerun NAME[,NAME]     # refit only these locked configs, redo compare.csv

Only the pupil input changes. Before: luminance-regressed arrays (data/processed_lumreg_v1) with the regression
APPROXIMATELY undone in code (pupil2.no_lum, "_nolum" inputs; per viewer x game the reconstruction correlates 0.83-1.00
with the true raw trace, median 0.99, and its luminance coefficient only r = 0.26 with the true one). Now: the true raw
(blink-cleaned, low-passed, z-scored per subject) trace, so "_nolum" is the identity (data.PUPIL_RAW).
Viewers: these fusion-path models (results/stable) always used the 14 fMRI viewers (ids "07".."20"), so old and new
cover the same 126 viewer x game streams; "old14" re-checks that (ids normalised, "07" == "7").
Settings: each model's locked setting from results/stable (chosen on the OLD data; not re-selected).
"""
import json

import numpy as np
import pandas as pd

from . import data as D
from . import fusion as FU
from . import nested as N
from . import paired_v2 as PV
from . import stable as ST
from . import tgt_common as TC

assert D.PUPIL_RAW, "run with the raw pupil arrays (E590_PUPIL unset)"
OUT = D.REPO / "results" / "pupil_raw"
OLD = D.REPO / "results" / "stable"
LOCKED = ["pupil_logreg_pupil_a0r6_gauss3", "late_logreg_pupil+ho69_a0r6_gauss3",
          "pupil_logreg_group_pupil_a0r6_gauss3", "late_logreg_group_pupil+ho69_a0r6_gauss3"]
EVERYPLAY = ("late_logreg_pupil+schaefer215_a0r6_gauss3", (1e-5, 1e-4, 0.25))
SHARED = {str(s) for s in range(7, 21)}


def ap_of(path, subjects=None, shift=0):
    P = TC.load_preds_file(path)
    tp = [(g, np.r_[np.ones(shift), r[:-shift]] if shift else r) for (g, s), r in sorted(P.items())
          if subjects is None or s == "group" or str(int(s)) in subjects]
    c = N.curves(tp, N.WINS["det"])
    ok = [(p, fa) for r, p, fa in zip(c["recall"], c["precision"], c["fa_min"]) if r is not None and p is not None and r >= 0.5]
    p50, fa50 = max(ok) if ok else (np.nan, np.nan)
    return N.event_ap(c), p50, fa50, len(tp)


def main(only=None):
    """only: refit just these locked configs (rows.csv updated in place), then redo the comparison."""
    ST.OUT = OUT
    cfgs = {c["name"]: c for c in FU.configs()}
    locked = pd.read_csv(OLD / "rows_locked.csv").set_index("base")
    if only:
        rows = pd.read_csv(OUT / "rows.csv").set_index("name")
        for nm in only:
            h = json.loads(locked.loc[nm, "modal_setting"])
            r = ST.refit(cfgs[nm], [tuple(h) if isinstance(h, list) else h] * 9, "locked")
            rows.loc[r["name"]] = pd.Series(r)
            print(f"{nm}: {r['det_event_ap']:.3f} (val {r['det_event_ap_val']:.3f})", flush=True)
        rows.reset_index().to_csv(OUT / "rows.csv", index=False)
        return compare()
    rows = []
    for nm in LOCKED:
        h = json.loads(locked.loc[nm, "modal_setting"])
        h = tuple(h) if isinstance(h, list) else h
        rows.append(ST.refit(cfgs[nm], [h] * 9, "locked"))
        print(f"{nm}: {rows[-1]['det_event_ap']:.3f} (val {rows[-1]['det_event_ap_val']:.3f})", flush=True)
    # every-play target (as experiments/everyplay_locked.py)
    tg = {}
    for g in D.GAMES:
        p, w = TC.target(g, "hard:all")
        tg[g] = ((p > 0).astype(np.int8), w)
    keep_targets = ST.W.targets
    ST.W.targets = lambda g, **kw: tg[g]
    FU.C_PUP, FU.C_LIN = (EVERYPLAY[1][0],), (EVERYPLAY[1][1],)
    rows.append(ST.refit(cfgs[EVERYPLAY[0]], [EVERYPLAY[1]] * 9, "locked_everyplay"))
    ST.W.targets = keep_targets
    print(f"everyplay: {rows[-1]['det_event_ap']:.3f} (val {rows[-1]['det_event_ap_val']:.3f})", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "rows.csv", index=False)
    compare()
    for nm, mode in [("late_logreg_pupil+ho69_a0r6_gauss3", "locked"), (EVERYPLAY[0], "locked_everyplay")]:
        r = PV.boot(f"{nm}__{mode}", "results/pupil_raw", f"{nm}__{mode}", "results/stable")
        print(f"[paired] raw - old, {nm}__{mode}: {r['diff']:+.3f} | games 95% [{r['game'][0]:+.3f}, {r['game'][1]:+.3f}] "
              f"| viewers 95% [{r['viewer'][0]:+.3f}, {r['viewer'][1]:+.3f}]", flush=True)


def compare():
    comp = []
    for nm, mode in [(n, "locked") for n in LOCKED] + [(EVERYPLAY[0], "locked_everyplay")]:
        f = f"{nm}__{mode}_seed0.npz"
        for shift in ((0, 3) if mode == "locked_everyplay" else (0,)):
            o_all, o14, new = ap_of(OLD / "preds" / f, shift=shift), ap_of(OLD / "preds" / f, SHARED, shift), \
                ap_of(OUT / "preds" / f, shift=shift)
            comp.append(dict(model=nm, mode=mode, shift_s=shift, old_ap=o_all[0], old_streams=o_all[3], old14_ap=o14[0],
                             old14_p50=o14[1], old14_fa50=o14[2], new_ap=new[0], new_p50=new[1], new_fa50=new[2],
                             new_streams=new[3], diff_vs_old14=new[0] - o14[0]))
            print(f"{nm:<45} {mode:<17} d={shift} | old {o_all[0]:.3f} ({o_all[3]} streams) | old 14 viewers {o14[0]:.3f} "
                  f"| raw pupil {new[0]:.3f} ({new[3]}) | diff {new[0] - o14[0]:+.3f}", flush=True)
    pd.DataFrame(comp).to_csv(OUT / "compare.csv", index=False)


if __name__ == "__main__":
    import sys
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else None)
