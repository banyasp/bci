"""First fMRI-only event models, run through the same nested CV, targets, thresholds and scoring as the pupil
(experiments/PROTOCOL.md, experiments/nested.py).

    python -m experiments.fmri_nested --worker 0 --nworkers 2     # results/fmri_nested/

Input at anchor second T: region signals for seconds T - p_a .. T + p_r (edge-padded), one row per (subject, second).
BOLD peaks ~4-8 s after neural activity, so semi-causal windows (p_r = 6) are where event responses can appear;
tunnel and causal windows test whether anything is visible at or before the event. Same Gaussian +-3 targets
(backward-only credit for tunnel / causal windows), same inner validation pairs, same alert-rate curves.
"group" inputs average the 14 subjects into one signal per game: a different (multi-viewer) task, labelled as such.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data as D
from . import fmri_data as F
from . import nested as N
from . import windowed as W
from .run_windows import side_of

OUT = D.REPO / "results" / ("fmri_nested" + D.EVENT_TAG)


C_LOGREG = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


@dataclass
class FSeq:
    game: int
    subject: str
    x: np.ndarray        # (T, R)


def sequences(atlas, group=False, resid=False):
    if atlas == "stim":                     # stimulus only (luminance, motion, their changes): one stream per game
        cov = F.covariates()
        return [FSeq(g, "stim", F.stimulus_inputs(g, cov)) for g in D.GAMES]
    if atlas == "ho69isc":                  # Harvard-Oxford regions that follow the clip (ISC >= superior parietal lobule's)
        names = F.names("ho69")
        keep = [names.index(n) for n in ISC_REGIONS]
        X = F.load("ho69")
        return [FSeq(g, s, X[g][i][:, keep]) for g in D.GAMES for i, s in enumerate(F.SUBJECTS)]
    plus_stim = atlas.endswith("+stim")
    atlas = atlas.replace("+stim", "")
    X = F.residualize(F.load(atlas)) if resid else F.load(atlas)
    if plus_stim:                           # fMRI and the same seconds' stimulus inputs side by side
        cov = F.covariates()
        S = {g: F.stimulus_inputs(g, cov) for g in D.GAMES}
        return [FSeq(g, s, np.concatenate([X[g][i], S[g]], 1)) for g in D.GAMES for i, s in enumerate(F.SUBJECTS)]
    if group:
        return [FSeq(g, "group", np.nanmean(X[g], 0)) for g in D.GAMES]
    return [FSeq(g, s, X[g][i]) for g in D.GAMES for i, s in enumerate(F.SUBJECTS)]


# The 12 Harvard-Oxford regions whose inter-subject correlation (label-free; experiments/fmri_explore.py, all 9 clips)
# is at least the superior parietal lobule's 0.347; the next region (Heschl's gyrus) drops to 0.249.
ISC_REGIONS = ["cort_Lingual Gyrus", "cort_Occipital Pole", "cort_Occipital Fusiform Gyrus",
               "cort_Lateral Occipital Cortex, inferior division", "cort_Superior Temporal Gyrus, posterior division",
               "cort_Temporal Occipital Fusiform Cortex", "cort_Intracalcarine Cortex",
               "cort_Superior Temporal Gyrus, anterior division", "cort_Planum Temporale", "cort_Supracalcarine Cortex",
               "cort_Cuneal Cortex", "cort_Superior Parietal Lobule"]


def window(x, p_a, p_r):
    T = len(x)
    idx = np.clip(np.arange(T)[:, None] + np.arange(-p_a, p_r + 1)[None, :], 0, T - 1)
    return x[idx].reshape(T, -1).astype(np.float32)


def configs():
    cfgs = []
    for atlas in ("hyp6", "yeo17", "ho69", "schaefer215"):
        for p_a, p_r in [(0, 0), (4, 0), (0, 6), (2, 6)]:
            cfgs.append(dict(model="logreg", atlas=atlas, group=False, p_a=p_a, p_r=p_r))
    for atlas in ("yeo17", "ho69"):
        for p_a, p_r in [(0, 6), (2, 6)]:
            cfgs.append(dict(model="svm_rbf", atlas=atlas, group=False, p_a=p_a, p_r=p_r))
    for atlas in ("yeo17", "ho69"):
        cfgs.append(dict(model="logreg", atlas=atlas, group=True, p_a=0, p_r=6))
    # is it just the video? stimulus-only baseline, and fMRI with the stimulus regressed out
    for p_a, p_r in [(0, 0), (4, 0), (0, 6), (2, 6)]:
        cfgs.append(dict(model="logreg", atlas="stim", group=False, p_a=p_a, p_r=p_r))
    for atlas in ("yeo17", "ho69"):
        for p_a, p_r in [(0, 6), (2, 6)]:
            cfgs.append(dict(model="logreg", atlas=atlas, group=False, resid=True, p_a=p_a, p_r=p_r))
    # only the regions that follow the clip (ISC >= superior parietal lobule)
    for p_a, p_r in [(0, 0), (4, 0), (0, 6), (2, 6)]:
        cfgs.append(dict(model="logreg", atlas="ho69isc", group=False, p_a=p_a, p_r=p_r))
    for p_a, p_r in [(0, 6), (2, 6)]:
        cfgs.append(dict(model="svm_rbf", atlas="ho69isc", group=False, p_a=p_a, p_r=p_r))
    # does the brain add anything beyond the video? fMRI + stimulus vs stimulus only
    for atlas in ("yeo17+stim", "ho69+stim"):
        for p_a, p_r in [(0, 6), (2, 6)]:
            cfgs.append(dict(model="logreg", atlas=atlas, group=False, p_a=p_a, p_r=p_r))
    for c in cfgs:
        c.setdefault("resid", False)
        c["side"] = side_of(c["p_r"])
        kind = "stim" if c["atlas"] == "stim" else f"fmri-{'group-' if c['group'] else ''}{'resid-' if c['resid'] else ''}{c['atlas']}"
        c["kind"] = kind
        c["name"] = f"{c['model']}_{kind}_a{c['p_a']}r{c['p_r']}_gauss3"
        c["seed"] = 0
    return cfgs


def run_config(c):
    t0 = time.time()
    seqs = sequences(c["atlas"], c["group"], c.get("resid", False))
    X = {(s.game, s.subject): window(s.x, c["p_a"], c["p_r"]) for s in seqs}
    tgt = {g: W.targets(g, side=c["side"], **N.TARGET) for g in D.GAMES}
    hp_name, cands = N.hp_space(c["model"])
    if c["model"] == "logreg":                  # nested.C_GRID's floor (0.001) was chosen in almost every fold: extend it
        cands = list(C_LOGREG)

    def stack(games):
        ss = [s for s in seqs if s.game in games]
        return (ss, np.concatenate([X[s.game, s.subject] for s in ss]),
                np.concatenate([tgt[s.game][0] for s in ss]), np.concatenate([tgt[s.game][1] for s in ss]))

    test_preds, val_preds, records, val_ids = [], [], [], []
    for test_g in D.GAMES:
        rest = [g for g in D.GAMES if g != test_g]
        pairs = N.inner_pairs(rest)
        scores = {str(h): [] for h in cands}
        inner = []
        for pair in pairs:
            _, Xtr, ytr, wtr = stack([g for g in rest if g not in pair])
            vs, Xva, yva, _ = stack(pair)
            wb = W.balance(ytr, wtr)
            ms = {}
            for h in cands:
                m = N.build(c["model"], h).fit(Xtr, ytr, wb, Xva, yva)
                scores[str(h)].append(N.WM._auprc(yva, m.score(Xva)))
                ms[str(h)] = m
            inner.append((vs, ms, Xtr))
        means = {h: float(np.mean(v)) for h, v in scores.items()}
        best = max(cands, key=lambda h: means[str(h)])
        order = sorted(means.values(), reverse=True)
        records.append(dict(test_game=test_g, inner_pairs=[list(p) for p in pairs], hp=hp_name, candidates=cands,
                            inner_scores=scores, inner_mean=means, chosen=best, chosen_mean=means[str(best)],
                            margin=(order[0] - order[1]) if len(order) > 1 else None))
        for vs, ms, Xtr in inner:
            m = ms[str(best)]
            rf = N.rate_fn(m.score(Xtr))
            val_preds += [(s.game, rf(m.score(X[s.game, s.subject]))) for s in vs]
            val_ids += [(test_g, s.game, s.subject) for s in vs]
        _, Xtr, ytr, wtr = stack(rest)
        m = N.build(c["model"], best).fit(Xtr, ytr, W.balance(ytr, wtr), Xtr[:50], ytr[:50])
        rf = N.rate_fn(m.score(Xtr))
        test_preds += [(s.game, s.subject, rf(m.score(X[s.game, s.subject]))) for s in seqs if s.game == test_g]

    chosen = [r["chosen"] for r in records]
    row = dict(name=c["name"], model=c["model"], kind=c["kind"], resid=c.get("resid", False),
               atlas=c["atlas"], group=c["group"], p_a=c["p_a"], p_r=c["p_r"], target="gauss3", side=c["side"],
               dims=next(iter(X.values())).shape[1], hp=hp_name, hp_chosen=json.dumps(chosen),
               hp_consistent=len(set(map(str, chosen))) == 1, hp_mode_share=max(chosen.count(v) for v in chosen) / 9,
               val_auprc=float(np.mean([r["chosen_mean"] for r in records])))
    cv = {}
    for k, win in N.WINS.items():
        tp = [(g, r) for g, _, r in test_preds]
        a, lo, hi, base = N.auprc_ci(tp, win)
        row.update({f"{k}_auprc": a, f"{k}_auprc_lo": lo, f"{k}_auprc_hi": hi, f"{k}_base_rate": base})
        cv[k] = {"test": N.curves(tp, win), "val": N.curves(val_preds, win)}
        row[f"{k}_event_ap"] = N.event_ap(cv[k]["test"])
        row[f"{k}_event_ap_val"] = N.event_ap(cv[k]["val"])
        row[f"{k}_event_ap_chunk"] = N.event_ap(cv[k]["test"], "_chunk")
        row[f"{k}_event_ap_val_chunk"] = N.event_ap(cv[k]["val"], "_chunk")
    row["minutes"] = round((time.time() - t0) / 60, 2)
    for sub in ("hparams", "curves", "preds"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    (OUT / "hparams" / f"{c['name']}.json").write_text(json.dumps(records, indent=1))
    (OUT / "curves" / f"{c['name']}.json").write_text(json.dumps({"alerts": [float(a) for a in N.ALERTS], **cv}))
    np.savez_compressed(OUT / "preds" / f"{c['name']}_seed0.npz", games=np.array([g for g, _, _ in test_preds]),
                        subjects=np.array([s for _, s, _ in test_preds]),
                        **{f"score_{i}": -r for i, (_, _, r) in enumerate(test_preds)})
    np.savez_compressed(OUT / "preds" / f"{c['name']}_val.npz", ids=np.array(val_ids, dtype=object).astype(str),
                        **{f"rate_{i}": r.astype(np.float32) for i, (_, r) in enumerate(val_preds)})
    return row


def load_results():
    fs = sorted(OUT.glob("rows_*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--match", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / f"rows_w{args.worker}.csv"
    cfgs = [c for c in configs() if args.match is None or args.match in c["name"]]
    cfgs = sorted(cfgs, key=lambda c: (c["model"] != "svm_rbf", c["atlas"] != "schaefer215", c["name"]))[args.worker::args.nworkers]
    done = set(pd.read_csv(csv).name) if csv.exists() else set()
    for c in cfgs:
        if c["name"] in done:
            continue
        row = run_config(c)
        pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        print(f"{c['name']:<40} det AUPRC {row['det_auprc']:.3f} ({row['det_auprc_lo']:.3f}-{row['det_auprc_hi']:.3f}) "
              f"event AP {row['det_event_ap']:.3f} (val {row['det_event_ap_val']:.3f}) | ant {row['ant_event_ap']:.3f} | "
              f"{row['hp']} {row['hp_chosen']} {'' if row['hp_consistent'] else 'INCONSISTENT'} | {row['minutes']}m", flush=True)


if __name__ == "__main__":
    main()
