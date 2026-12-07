"""Pupil + fMRI combined models, through the same nested CV, targets, alert-rate thresholds and per-event scoring as
everything else (experiments/PROTOCOL.md).

    python -m experiments.fusion --worker 0 --nworkers 3      # results/fusion/

The 14 viewers who have both (fMRI subject "07" is pupil subject "7"). Every input is semi-causal, anchored at the
event second T and looking ahead to T+6 (the alarm is delivered 6 s late, like the fMRI-only models).
  pupil part : deployment-faithful pupil (luminance regression undone, experiments/pupil2.no_lum), the round-2 winner's
               two inputs: z-scored level over [T, T] against the previous 30 s, and feat3 over [T-2, T+4]  (22 dims)
  fMRI part  : region signals over [T, T+6] (Harvard-Oxford 63 regions, or Schaefer 215)
Combinations:
  early  : one model on the concatenated inputs (logistic regression or RBF SVM)
  late   : one logistic regression per modality; each score becomes its training-set percentile and the two are mixed
           with weight alpha on the pupil. alpha in {0, .25, .5, .75, 1} and both C's are chosen in the inner loop,
           so alpha = 0 (fMRI only) and alpha = 1 (pupil only) are allowed answers.
  pupil / fmri : single-modality baselines on exactly the same viewers, seconds and C grid.
  group  : the 14-viewer average of each modality (a different, multi-viewer task; labelled as such).
The logistic regressions for fMRI chose C = 0.001, the bottom of nested.C_GRID, in almost every fold: the grid here
extends down to 1e-7 (a first pass with a 1e-5 floor still hit the floor for the 14-viewer models and the pupil).
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")

import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd

from . import data as D
from . import fmri_data as F
from . import nested as N
from . import pupil2 as P2
from . import windowed as W
from . import wmodels as WM
from .fmri_nested import window

OUT = D.REPO / "results" / ("fusion" + D.EVENT_TAG)
PUPIL_KIND = "zl_b30_g0_nolum@a0r0&feat3_nolum@a2r4"
C_LIN = (1e-7, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 1e-2)
C_PUP = (1e-5, 1e-4, 1e-3, 1e-1)
C_SVM = (1e-3, 1e-2, 1e-1)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
P_A, P_R = 0, 6


# ------------------------------------------------------------------ inputs
_PUPIL = {}


def pupil_seqs():
    if not _PUPIL:
        for s in D.load_sequences("individual"):
            _PUPIL[s.game, s.subject] = s
    return _PUPIL


def pupil_input(g, subj):
    """(T, 4) deployment-faithful pupil input for fMRI subject subj ('07' -> pupil '7'), or the 14-viewer average."""
    ps = pupil_seqs()
    if subj == "group":
        x = np.mean([P2.no_lum(ps[g, str(int(s))]).x20 for s in F.SUBJECTS], 0).astype(np.float32)
        return P2.make_input(D.Seq(g, "group", x), dict(kind=PUPIL_KIND.replace("_nolum", ""), p_a=P_A, p_r=P_R))
    return P2.make_input(ps[g, str(int(subj))], dict(kind=PUPIL_KIND, p_a=P_A, p_r=P_R))


_FMRI = {}


def fmri_input(g, subj, atlas):
    if atlas not in _FMRI:
        _FMRI[atlas] = F.load(atlas)                         # ho69's non-regions already dropped (63 regions)
    X = _FMRI[atlas][g]
    x = np.nanmean(X, 0) if subj == "group" else X[F.SUBJECTS.index(subj)]
    return window(x, P_A, P_R)


def inputs(c):
    subs = ["group"] if c["group"] else list(F.SUBJECTS)
    X = {}
    for g in D.GAMES:
        for s in subs:
            parts = []
            if c["pupil"]:
                parts.append(pupil_input(g, s))
            if c["atlas"]:
                parts.append(fmri_input(g, s, c["atlas"]))
            X[g, s] = np.concatenate(parts, 1).astype(np.float32)
    return [(g, s) for g in D.GAMES for s in subs], X


# ------------------------------------------------------------------ models
class Late:
    """Per-modality logistic regressions on column blocks [0, d) and [d, end); percentile scores mixed with alpha."""
    def __init__(self, d):
        self.d = d

    def fit_members(self, Xtr, ytr, wtr):
        """Fit each member for each of its C's; keep their training-score references."""
        self.m = {}
        for part, cols, grid in (("p", slice(0, self.d), C_PUP), ("f", slice(self.d, None), C_LIN)):
            for C in grid:
                m = WM.WLinear("logreg", C_grid=(C,)).fit(Xtr[:, cols], ytr, wtr, Xtr[:50, cols], ytr[:50])
                self.m[part, C] = (m, cols, np.sort(m.score(Xtr[:, cols])))
        return self

    def member_pct(self, X):
        return {k: P2._pct(ref, m.score(X[:, cols])) for k, (m, cols, ref) in self.m.items()}

    @staticmethod
    def mix(pct, hp):
        cp, cf, a = hp
        return a * pct["p", cp] + (1 - a) * pct["f", cf]


def hp_space(c):
    if c["fusion"] == "late":
        return "C_pupil|C_fmri|alpha", [tuple(h) for h in itertools.product(C_PUP, C_LIN, ALPHAS)]
    if c["model"] == "svm_rbf":
        return "C", list(C_SVM)
    if c["atlas"] is None:
        return "C", sorted(set(C_PUP + (1e-2, 1.0)))
    return "C", list(C_LIN)


def fit_predict(c, cands, Xtr, ytr, wtr, Xevals, d_pupil=None):
    """Scores on each matrix in Xevals for every candidate, plus scores on Xtr (for the alert-rate map)."""
    if c["fusion"] == "late":
        lt = Late(d_pupil).fit_members(Xtr, ytr, wtr)
        pt = lt.member_pct(Xtr)
        pe = [lt.member_pct(Xe) for Xe in Xevals]
        return {h: (Late.mix(pt, h), [Late.mix(p, h) for p in pe]) for h in cands}
    out = {}
    for h in cands:
        m = WM.WLinear(c["model"], C_grid=(h,)).fit(Xtr, ytr, wtr, Xtr[:50], ytr[:50])
        out[h] = (m.score(Xtr), [m.score(Xe) for Xe in Xevals])
    return out


# ------------------------------------------------------------------ configs
def configs():
    cs = []
    add = lambda **k: cs.append(dict(model="logreg", group=False, **k))
    add(fusion="pupil", pupil=True, atlas=None)
    for atlas in ("ho69", "schaefer215"):
        add(fusion="fmri", pupil=False, atlas=atlas)
        add(fusion="early", pupil=True, atlas=atlas)
        add(fusion="late", pupil=True, atlas=atlas)
    cs.append(dict(model="svm_rbf", group=False, fusion="early", pupil=True, atlas="ho69"))
    cs.append(dict(model="svm_rbf", group=False, fusion="fmri", pupil=False, atlas="ho69"))
    for fu, pu, at in (("pupil", True, None), ("fmri", False, "ho69"), ("early", True, "ho69"), ("late", True, "ho69")):
        cs.append(dict(model="logreg", group=True, fusion=fu, pupil=pu, atlas=at))
    for c in cs:
        c["name"] = f"{c['fusion']}_{c['model']}_{'group_' if c['group'] else ''}{'pupil' if c['pupil'] else ''}" \
                    f"{'+' if c['pupil'] and c['atlas'] else ''}{c['atlas'] or ''}_a{P_A}r{P_R}_gauss3"
    return cs


def run_config(c):
    t0 = time.time()
    keys, X = inputs(c)
    tgt = {g: W.targets(g, side="both", **N.TARGET) for g in D.GAMES}
    hp_name, cands = hp_space(c)
    d_pupil = pupil_input(keys[0][0], keys[0][1]).shape[1] if c["pupil"] else None

    def stack(games):
        ks = [k for k in keys if k[0] in games]
        return (ks, np.concatenate([X[k] for k in ks]), np.concatenate([tgt[k[0]][0] for k in ks]),
                np.concatenate([tgt[k[0]][1] for k in ks]))

    test_preds, val_preds, records, val_ids = [], [], [], []
    for test_g in D.GAMES:
        rest = [g for g in D.GAMES if g != test_g]
        pairs = N.inner_pairs(rest)
        scores = {str(h): [] for h in cands}
        inner = []
        for pair in pairs:
            _, Xtr, ytr, wtr = stack([g for g in rest if g not in pair])
            vks, Xva, yva, _ = stack(pair)
            res = fit_predict(c, cands, Xtr, ytr, W.balance(ytr, wtr), [Xva] + [X[k] for k in vks], d_pupil)
            for h in cands:
                scores[str(h)].append(WM._auprc(yva, res[h][1][0]))
            inner.append((vks, res))
        means = {h: float(np.mean(v)) for h, v in scores.items()}
        best = max(cands, key=lambda h: means[str(h)])
        order = sorted(means.values(), reverse=True)
        records.append(dict(test_game=test_g, inner_pairs=[list(p) for p in pairs], hp=hp_name,
                            candidates=[list(h) if isinstance(h, tuple) else h for h in cands],
                            inner_scores=scores, inner_mean=means, chosen=list(best) if isinstance(best, tuple) else best,
                            chosen_mean=means[str(best)], margin=order[0] - order[1] if len(order) > 1 else None))
        for vks, res in inner:
            rf = N.rate_fn(res[best][0])
            val_preds += [(k[0], rf(s)) for k, s in zip(vks, res[best][1][1:])]
            val_ids += [(test_g, k[0], k[1]) for k in vks]
        tks = [k for k in keys if k[0] == test_g]
        _, Xtr, ytr, wtr = stack(rest)
        res = fit_predict(c, [best], Xtr, ytr, W.balance(ytr, wtr), [X[k] for k in tks], d_pupil)
        rf = N.rate_fn(res[best][0])
        test_preds += [(k[0], k[1], rf(s)) for k, s in zip(tks, res[best][1])]

    chosen = [json.dumps(r["chosen"]) for r in records]
    row = dict(name=c["name"], fusion=c["fusion"], model=c["model"], group=c["group"], pupil=c["pupil"],
               atlas=c["atlas"] or "", p_a=P_A, p_r=P_R, target="gauss3", side="both", dims=next(iter(X.values())).shape[1],
               hp=hp_name, hp_chosen=json.dumps([r["chosen"] for r in records]), hp_consistent=len(set(chosen)) == 1,
               hp_mode_share=max(chosen.count(v) for v in chosen) / 9,
               val_auprc=float(np.mean([r["chosen_mean"] for r in records])))
    row["alpha_by_fold"] = json.dumps([r["chosen"][2] for r in records]) if c["fusion"] == "late" else ""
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
    fs = sorted(OUT.glob("rows_w*.csv"))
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
    cfgs = sorted(cfgs, key=lambda c: ("schaefer" not in (c["atlas"] or ""), c["model"] != "svm_rbf", c["name"]))[args.worker::args.nworkers]
    done = set(pd.read_csv(csv).name) if csv.exists() else set()
    for c in cfgs:
        if c["name"] in done:
            continue
        row = run_config(c)
        pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        print(f"{c['name']:<45} event AP {row['det_event_ap']:.3f} (val {row['det_event_ap_val']:.3f}) | ant "
              f"{row['ant_event_ap']:.3f} | {row['hp']} {row['hp_chosen']} {'' if row['hp_consistent'] else 'INCONSISTENT'}"
              f" | {row['minutes']}m", flush=True)


if __name__ == "__main__":
    main()
