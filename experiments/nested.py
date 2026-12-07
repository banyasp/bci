"""Nested cross-validation: rotating inner validation, alert-rate thresholds, per-event precision-recall curves.

    python -m experiments.nested --worker 0 --nworkers 5      # results/nested/ (rerunnable: finished configs skipped)
    python -m experiments.nested --quick --match logreg_feat3_a0r0
    python -m experiments.nested --suite pupil2 --out results/nested_pupil2 --worker 0 --nworkers 4
        (round 2: configs from experiments/pupil2.py, incl. the fixed MLP "mlp2"; results/nested/ untouched)

OUTER loop (measures the recipe): each of the 9 games is the test game once. Nothing chosen here.
INNER loop (chooses), on the other 8 games:
    the 8 games are split into 4 disjoint validation pairs (each game is validated exactly once; every
    pair has events; pairs as balanced in events as possible). For each candidate hyperparameter value:
    train on 6, score the 2, for each of the 4 pairs; the value's score is the mean of the 4 validation
    AUPRCs (per second, against the config's own training targets). The best value is refit on all 8
    and scored ONCE on the test game.
    Hyperparameters: C in {0.001, 0.01, 0.1, 1} for logreg / linear SVM / RBF SVM / clock models;
    MLP training length (validation AUPRC every 5 epochs up to 150, averaged over the 4 pairs, best epoch
    count refit); RVM, Mahalanobis, single feature and pupil z-score have none.
    Every outer fold's candidates, inner scores and choice are kept (results/nested/hparams/), and each
    config records whether the 9 outer folds chose the same value.

THRESHOLDS as ALERT RATES: a model's score s becomes "the share of its own training seconds (all
viewers) scoring at least s". Flagging seconds with alert rate <= a then means the same thing for every
fold model and every config, whatever its score scale. Validation predictions are converted with the
inner model's training seconds, test predictions with the refit model's.

PER-EVENT PRECISION-RECALL (swept over a grid of alert rates a), pooled over viewers and games:
    recall    = events with any flagged second in their scoring window / events
    alarms    = runs of flagged seconds (gaps <= 2 s merged), each run cut into 3 s pieces; one alarm per piece
    precision = alarms overlapping some event's scoring window / alarms
    FA/min    = false alarms per minute
Also the per-second curve (precision / recall over seconds inside scoring windows). Curves are computed
on VALIDATION (out-of-fold inner predictions at the chosen hyperparameter, pooled over the 9 outer folds;
use these to choose a config and operating point) and on TEST (pooled outer test predictions; use these
to measure the choice). Scoring windows: detection (event -2..+5 s) and anticipation (-3..0 s).
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from . import data as D
from . import evaluate as E
from . import windowed as W
from . import wmodels as WM
from .run_windows import WINDOWS, make_input, side_of

OUT = D.REPO / "results" / "nested"
C_GRID = (0.001, 0.01, 0.1, 1.0)
MLP_MAX_EPOCHS, MLP_EVERY = 150, 5
CHUNK_S = 3                                            # secondary rule: a flagged run counts one alarm per 3 s
REFRACTORY_S = 10                                      # main rule: an alarm, then silence for 10 s (re-arms if still flagged)
ALERTS = np.geomspace(5e-4, 0.6, 60)                   # alert-rate grid for the curves
WINS = {"det": (E.SCORE_PRE, E.SCORE_POST), "ant": (3, 0)}
N_BOOT = 500
TARGET = dict(scheme="gauss", B=3, sigma=1.5)


# ------------------------------------------------------------------ configs
def configs():
    cfgs = []

    def add(model, kind, p_a, p_r, side):
        tag = "" if side == side_of(p_r) else f"_{side}"
        cfgs.append(dict(name=f"{model}_{kind}_a{p_a}r{p_r}_gauss3{tag}", model=model, kind=kind, p_a=p_a, p_r=p_r,
                         target="gauss3", side=side, seed=0))

    for kind, ws in WINDOWS.items():
        for p_a, p_r in ws:
            for model in ("logreg", "svm_linear", "svm_rbf", "rvm", "mlp", "stump", "mahal"):
                add(model, kind, p_a, p_r, side_of(p_r))
    for p_a, p_r in WINDOWS["feat3"]:
        add("zlevel", "zlevel", p_a, p_r, side_of(p_r))
        add("logreg", "clock+feat3", p_a, p_r, side_of(p_r))
    for side in ("left", "both"):
        add("clock", "clock", 0, 0, side)
    return cfgs


# ------------------------------------------------------------------ inner splits
def _matchings(items):
    if not items:
        yield []
        return
    a = items[0]
    for i in range(1, len(items)):
        rest = items[1:i] + items[i + 1:]
        for m in _matchings(rest):
            yield [(a, items[i])] + m


def inner_pairs(games):
    """Partition 8 games into 4 validation pairs: every pair has events, event counts as even as possible."""
    def key(m):
        ev = [D.N_EVENTS[a] + D.N_EVENTS[b] for a, b in m]
        return (-min(ev), float(np.var(ev)), m)
    return min(_matchings(sorted(games)), key=key)


# ------------------------------------------------------------------ models
class MLPTrack:
    """WMLP training loop that keeps validation AUPRC and weights every MLP_EVERY epochs (no early stop),
    so the inner loop can average the curves over its 4 pairs and pick one training length."""
    def __init__(self, seed=0, hidden=(5, 3), lr=1e-2, wd=1e-3, dropout=0.0):
        self.seed, self.hidden, self.lr, self.wd, self.dropout = seed, tuple(hidden), lr, wd, dropout

    def fit(self, Xtr, ytr, wtr, Xva, yva, epochs=MLP_MAX_EPOCHS, every=MLP_EVERY):
        torch.manual_seed(self.seed)
        self.sc = StandardScaler().fit(Xtr)
        X = torch.tensor(self.sc.transform(Xtr), dtype=torch.float32)
        y, w = torch.tensor(ytr, dtype=torch.float32), torch.tensor(wtr, dtype=torch.float32)
        Xv = None if Xva is None else torch.tensor(self.sc.transform(Xva), dtype=torch.float32)
        layers, d = [], X.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ReLU()] + ([nn.Dropout(self.dropout)] if self.dropout else [])
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, 1))
        lossf = nn.BCEWithLogitsLoss(reduction="none")
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        self.curve, self.states = [], {}
        for ep in range(1, epochs + 1):
            self.net.train()
            for idx in torch.randperm(len(X)).split(1024):
                opt.zero_grad()
                l = (lossf(self.net(X[idx]).squeeze(1), y[idx]) * w[idx]).sum() / w[idx].sum()
                l.backward()
                opt.step()
            if Xv is not None and ep % every == 0:
                self.net.eval()
                with torch.no_grad():
                    self.curve.append(WM._auprc(yva, self.net(Xv).squeeze(1).numpy()))
                self.states[ep] = copy.deepcopy(self.net.state_dict())
        return self

    def use_epoch(self, ep):
        self.net.load_state_dict(self.states[ep])
        return self

    def score(self, X):
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor(self.sc.transform(X), dtype=torch.float32)).squeeze(1).numpy()


def hp_space(model, c=None):
    if model in ("logreg", "svm_linear", "svm_rbf", "clock"):
        return "C", list(C_GRID)
    if model == "mlp":
        return "epochs", list(range(MLP_EVERY, MLP_MAX_EPOCHS + 1, MLP_EVERY))
    if model == "mlp2":        # fixed MLP: (shape index, weight-decay index, epochs), epochs >= min_epochs
        o = c["mlp"]
        return "shape|wd|epochs", [(si, wi, ep) for si in range(len(o["shapes"])) for wi in range(len(o["wds"]))
                                   for ep in range(MLP_EVERY, o["max_epochs"] + 1, MLP_EVERY) if ep >= o["min_epochs"]]
    from . import pupil2
    if model in pupil2.MODELS:
        return pupil2.hp_space(model)
    return None, [None]


def build(model, hp):
    if model in ("logreg", "svm_linear", "svm_rbf", "clock"):
        return WM.WLinear("logreg" if model == "clock" else model, C_grid=(hp,))
    from . import pupil2
    if model in pupil2.MODELS:
        return pupil2.build(model, hp)
    return WM.make({"zlevel": "stump"}.get(model, model))


def _mlp2(c, si, wi, seed=None):
    o = c["mlp"]
    return MLPTrack(seed=c["seed"] if seed is None else seed, hidden=o["shapes"][si], lr=o.get("lr", 1e-2),
                    wd=o["wds"][wi], dropout=o.get("dropout", 0.0))


# ------------------------------------------------------------------ alert rates + curves
def rate_fn(model_scores_on_train):
    ref = np.sort(model_scores_on_train)
    return lambda s: 1.0 - np.searchsorted(ref, s, "left") / len(ref)


def _alarm_counts(on, cum):
    """Secondary rule: (#alarms, #real) with runs (gaps <= MERGE_GAP_S merged) split into CHUNK_S-second alarms."""
    idx = np.flatnonzero(on)
    if not len(idx):
        return 0, 0
    br = np.flatnonzero(np.diff(idx) > E.MERGE_GAP_S + 1)
    starts, ends = np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]]
    nch = (ends - starts + CHUNK_S) // CHUNK_S                      # ceil(length / CHUNK_S)
    first = np.repeat(np.cumsum(nch) - nch, nch)
    cs = np.repeat(starts, nch) + CHUNK_S * (np.arange(nch.sum()) - first)
    ce = np.minimum(cs + CHUNK_S - 1, np.repeat(ends, nch))
    return int(nch.sum()), int(((cum[ce + 1] - cum[cs]) > 0).sum())


def select_hp(scores, order, rule="1se"):
    """Protocol v2 hyperparameter choice from inner-loop validation scores.
    scores: {str(candidate): [score on each inner validation pair]}; order: candidates from SIMPLEST (most
    regularised: smallest C, fewest components, ...) to most complex.
    rule "best": the highest mean. rule "1se" (default from 2026-12-06): the simplest candidate whose mean is within one
    standard error (over the inner pairs) of the best mean. The 1-SE rule trades a little validation score for a choice
    that is far more stable across outer folds, so one setting tends to describe every fold's model.
    Returns (chosen, info) with the best candidate, its mean and SE, and the threshold used."""
    means = {k: float(np.mean(v)) for k, v in scores.items()}
    best = max(order, key=lambda h: means[str(h)])
    v = np.asarray(scores[str(best)], float)
    se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
    thr = means[str(best)] - se
    chosen = best if rule == "best" else next(h for h in order if means[str(h)] >= thr)
    return chosen, dict(best=best, best_mean=means[str(best)], best_se=se, threshold=thr, chosen_mean=means[str(chosen)])


def stability(chosen):
    """Share of outer folds that chose the most common setting, and that setting."""
    keys = [json.dumps(c) for c in chosen]
    mode = max(set(keys), key=keys.count)
    return keys.count(mode) / len(keys), json.loads(mode)


def alarm_onsets(on, refr=REFRACTORY_S):
    """Main alarm rule ("buzz once, then silence"): fire at a flagged second, stay silent for refr s, then fire again
    at the next flagged second. on: (T,) bool, the model's output above threshold."""
    idx = np.flatnonzero(on)
    out, k = [], 0
    while k < len(idx):                                    # jump from one alarm to the first flagged second >= t + refr
        t = idx[k]
        out.append(t)
        k = int(np.searchsorted(idx, t + refr, "left"))
    return np.asarray(out, int)


def curves(preds, win):
    """preds: list of (game, alert-rate array). PR curves over ALERTS.
    Main (recall, precision, fa_min): alarms = alarm_onsets (one alarm, then REFRACTORY_S s of silence); an event is
      detected if an alarm falls in [e - win[0], e + win[1]]; an alarm is real if it falls in some event's window.
    Secondary (*_chunk): any flagged second in the window detects the event; a flagged run (gaps <= MERGE_GAP_S
      merged) counts one alarm per CHUNK_S s, real if the chunk touches an event window.
    Per second (sec_*): flagged seconds vs in-window seconds."""
    ylab = {g: D.labels(g, *win) for g in D.GAMES}
    cum = {g: np.r_[0, np.cumsum(ylab[g])] for g in D.GAMES}
    secs = sum(len(r) for _, r in preds)
    keys = ("recall", "precision", "fa_min", "recall_chunk", "precision_chunk", "fa_min_chunk", "sec_recall", "sec_precision")
    out = {k: [] for k in keys}
    for a in ALERTS:
        h = n_ev = n_al = n_true = h_c = n_al_c = n_true_c = tp = fl = pos = 0
        for g, r in preds:
            on = r <= a
            ev = D.EVENTS[g]
            y = ylab[g]
            n_ev += len(ev)
            al = alarm_onsets(on)
            n_al += len(al)
            n_true += int(y[al].sum()) if len(al) else 0
            ind = np.zeros(len(on), bool)
            ind[al] = True
            h += sum(bool(ind[max(0, e - win[0]): e + win[1] + 1].any()) for e in ev)
            h_c += sum(bool(on[max(0, e - win[0]): e + win[1] + 1].any()) for e in ev)
            n, t = _alarm_counts(on, cum[g])
            n_al_c += n
            n_true_c += t
            tp += int((on & (y == 1)).sum())
            fl += int(on.sum())
            pos += int(y.sum())
        mins = secs / 60
        vals = (h / n_ev if n_ev else np.nan, n_true / n_al if n_al else np.nan, (n_al - n_true) / mins,
                h_c / n_ev if n_ev else np.nan, n_true_c / n_al_c if n_al_c else np.nan, (n_al_c - n_true_c) / mins,
                tp / pos if pos else np.nan, tp / fl if fl else np.nan)
        for k, v in zip(keys, vals):
            out[k].append(v)
    return {k: [None if not np.isfinite(v) else round(float(v), 5) for v in vals] for k, vals in out.items()}


def event_ap(c, suffix=""):
    """Area under the per-event PR curve (interpolated precision, step-wise over recall). suffix="_chunk": old rule."""
    pts = sorted((r, p) for r, p in zip(c["recall" + suffix], c["precision" + suffix]) if r is not None and p is not None)
    if not pts:
        return np.nan
    rec = np.array([0.0] + [r for r, _ in pts])
    prec = np.array([pts[0][1]] + [p for _, p in pts])
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(rec) * prec[1:]))


def auprc_ci(preds, win, seed=0):
    """Per-second AUPRC of -alert rate, with the 30 s block bootstrap (blocks shared across viewers)."""
    blocks = {}
    for g, r in preds:
        y = D.labels(g, *win)
        b = np.arange(len(r)) // E.BLOCK_S
        for k in np.unique(b):
            m = b == k
            B = blocks.setdefault((g, k), [[], []])
            B[0].append(-r[m])
            B[1].append(y[m])
    keys = list(blocks)

    def ap(sel):
        y = np.concatenate([x for k in sel for x in blocks[k][1]])
        s = np.concatenate([x for k in sel for x in blocks[k][0]])
        return average_precision_score(y, s) if y.any() else np.nan

    rng = np.random.default_rng(seed)
    boots = [ap([keys[i] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(N_BOOT)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    y_all = np.concatenate([D.labels(g, *win) for g, _ in preds])
    return ap(keys), lo, hi, float(y_all.mean())


# ------------------------------------------------------------------ one config
def run_config(c, quick=False):
    t0 = time.time()
    seqs = D.load_sequences("individual")
    if "group" in c["kind"]:                               # different task: viewer-averaged signal (labelled)
        seqs = D.load_sequences("group")
    from . import pupil2
    X = {(s.game, s.subject): pupil2.make_input(s, c) for s in seqs}
    tgt = {g: W.targets(g, side=c["side"], **TARGET) for g in D.GAMES}
    hp_name, cands = hp_space(c["model"], c)
    if quick and c["model"] == "mlp":
        global MLP_MAX_EPOCHS
        MLP_MAX_EPOCHS = 20
        hp_name, cands = "epochs", list(range(MLP_EVERY, 21, MLP_EVERY))

    def stack(games):
        ss = [s for s in seqs if s.game in games]
        Xs = np.concatenate([X[s.game, s.subject] for s in ss])
        y = np.concatenate([tgt[s.game][0] for s in ss])
        w = np.concatenate([tgt[s.game][1] for s in ss])
        return ss, Xs, y, w

    test_preds, val_preds, records, val_ids = [], [], [], []
    for test_g in D.GAMES:
        rest = [g for g in D.GAMES if g != test_g]
        pairs = inner_pairs(rest)
        scores = {str(h): [] for h in cands}                       # candidate -> 4 inner validation AUPRCs
        inner = []                                                 # per pair: (val seqs, models by candidate, rate fn)
        for pair in pairs:
            trg = [g for g in rest if g not in pair]
            _, Xtr, ytr, wtr = stack(trg)
            vs, Xva, yva, _ = stack(pair)
            wb = W.balance(ytr, wtr)
            if c["model"] == "mlp":
                m = MLPTrack(seed=c["seed"]).fit(Xtr, ytr, wb, Xva, yva, epochs=max(cands))
                for h, a in zip(cands, m.curve):
                    scores[str(h)].append(a)
                inner.append((vs, {"mlp": m}, Xtr))
            elif c["model"] == "mlp2":
                ms = {}
                for si in range(len(c["mlp"]["shapes"])):
                    for wi in range(len(c["mlp"]["wds"])):
                        m = _mlp2(c, si, wi).fit(Xtr, ytr, wb, Xva, yva, epochs=c["mlp"]["max_epochs"])
                        ms[si, wi] = m
                        for k, a in enumerate(m.curve):
                            h = (si, wi, (k + 1) * MLP_EVERY)
                            if str(h) in scores:
                                scores[str(h)].append(a)
                inner.append((vs, ms, Xtr))
            else:
                ms = {}
                for h in cands:
                    m = build(c["model"], h).fit(Xtr, ytr, wb, Xva, yva)
                    scores[str(h)].append(WM._auprc(yva, m.score(Xva)))
                    ms[str(h)] = m
                inner.append((vs, ms, Xtr))
        means = {h: float(np.mean(v)) for h, v in scores.items()}
        if c["model"] == "mlp2":                           # ties -> MORE epochs, then the smaller net
            best = max(cands, key=lambda h: (means[str(h)], h[2], -h[0], -h[1]))
        else:
            best = max(cands, key=lambda h: (means[str(h)], -(h or 0) if hp_name == "epochs" else 0))
        order = sorted(means.values(), reverse=True)
        records.append(dict(test_game=test_g, inner_pairs=[list(p) for p in pairs], hp=hp_name,
                            candidates=[h for h in cands], inner_scores=scores, inner_mean=means, chosen=best,
                            chosen_mean=means[str(best)], margin=(order[0] - order[1]) if len(order) > 1 else None))
        # out-of-fold validation predictions at the chosen value, as alert rates of each inner model
        for vs, ms, Xtr in inner:
            if c["model"] == "mlp":
                m = ms["mlp"].use_epoch(best)
            elif c["model"] == "mlp2":
                m = ms[best[0], best[1]].use_epoch(best[2])
            else:
                m = ms[str(best)]
            rf = rate_fn(m.score(Xtr))
            val_preds += [(s.game, rf(m.score(X[s.game, s.subject]))) for s in vs]
            val_ids += [(test_g, s.game, s.subject) for s in vs]
        # refit on all 8 with the chosen value, score the test game once
        _, Xtr, ytr, wtr = stack(rest)
        wb = W.balance(ytr, wtr)
        if c["model"] == "mlp":
            m = MLPTrack(seed=c["seed"]).fit(Xtr, ytr, wb, None, None, epochs=best)
        elif c["model"] == "mlp2":
            m = _mlp2(c, best[0], best[1]).fit(Xtr, ytr, wb, None, None, epochs=best[2])
            for retry in range(1, 4):                      # a dead (constant) refit net cannot rank: reseed
                if np.std(m.score(Xtr)) > 1e-6:
                    break
                records[-1]["refit_reseeded"] = retry
                m = _mlp2(c, best[0], best[1], seed=c["seed"] + 100 * retry).fit(Xtr, ytr, wb, None, None,
                                                                                epochs=best[2])
        else:
            m = build(c["model"], best).fit(Xtr, ytr, wb, Xtr[:50], ytr[:50])
        rf = rate_fn(m.score(Xtr))
        test_preds += [(s.game, s.subject, rf(m.score(X[s.game, s.subject]))) for s in seqs if s.game == test_g]

    chosen = [r["chosen"] for r in records]
    if c["model"] == "mlp2":
        o = c["mlp"]
        chosen = [[list(o["shapes"][h[0]]), o["wds"][h[1]], h[2]] for h in chosen]
    row = dict(name=c["name"], model=c["model"], kind=c["kind"], p_a=c["p_a"], p_r=c["p_r"], target=c["target"],
               side=c["side"], dims=next(iter(X.values())).shape[1], hp=hp_name, hp_chosen=json.dumps(chosen),
               hp_consistent=len(set(map(str, chosen))) == 1,
               hp_mode_share=max(chosen.count(v) for v in chosen) / len(chosen),
               val_auprc=float(np.mean([r["chosen_mean"] for r in records])))
    cv = {}
    for k, win in WINS.items():
        tp = [(g, r) for g, _, r in test_preds]
        a, lo, hi, base = auprc_ci(tp, win)
        row.update({f"{k}_auprc": a, f"{k}_auprc_lo": lo, f"{k}_auprc_hi": hi, f"{k}_base_rate": base})
        cv[k] = {"test": curves(tp, win), "val": curves(val_preds, win)}
        row[f"{k}_event_ap"] = event_ap(cv[k]["test"])
        row[f"{k}_event_ap_val"] = event_ap(cv[k]["val"])
        row[f"{k}_event_ap_chunk"] = event_ap(cv[k]["test"], "_chunk")
        row[f"{k}_event_ap_val_chunk"] = event_ap(cv[k]["val"], "_chunk")
    row["minutes"] = round((time.time() - t0) / 60, 2)
    for sub in ("hparams", "curves", "preds"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    (OUT / "hparams" / f"{c['name']}.json").write_text(json.dumps(records, indent=1))
    (OUT / "curves" / f"{c['name']}.json").write_text(json.dumps({"alerts": [float(a) for a in ALERTS], **cv}))
    np.savez_compressed(OUT / "preds" / f"{c['name']}_seed0.npz",
                        games=np.array([g for g, _, _ in test_preds]), subjects=np.array([s for _, s, _ in test_preds]),
                        **{f"score_{i}": -r for i, (_, _, r) in enumerate(test_preds)})
    if True:                                           # keep the validation alert rates (lets curves be re-scored)
        np.savez_compressed(OUT / "preds" / f"{c['name']}_val.npz", ids=np.array(val_ids, dtype=object).astype(str),
                            **{f"rate_{i}": r.astype(np.float32) for i, (_, r) in enumerate(val_preds)})
    return row


def load_results():
    fs = sorted(OUT.glob("rows_*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def set_out(path):
    global OUT
    OUT = D.REPO / path if not str(path).startswith("/") else type(D.REPO)(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--match", default=None)
    ap.add_argument("--out", default=None, help="output dir (default results/nested)")
    ap.add_argument("--suite", default="base", help="base (configs() here) or a pupil2 suite name")
    ap.add_argument("--csv", default=None, help="rows CSV name (default rows_w{worker}.csv)")
    ap.add_argument("--reverse", action="store_true", help="walk the config list from the end (extra workers)")
    args = ap.parse_args()
    if args.out:
        set_out(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / (args.csv or (f"quick_w{args.worker}.csv" if args.quick else f"rows_w{args.worker}.csv"))
    if args.suite == "base":
        allc = configs()
    else:
        from . import pupil2
        allc = pupil2.configs(args.suite)
    cfgs = [c for c in allc if args.match is None or args.match in c["name"]]
    slow = {"svm_rbf": 0, "rvm": 1, "mlp": 2}
    if args.suite == "base":
        cfgs = sorted(cfgs, key=lambda c: (slow.get(c["model"], 9), c["name"]))     # spread slow models over workers
    if args.reverse:
        cfgs = cfgs[::-1]
    cfgs = cfgs[args.worker::args.nworkers]
    done = set(pd.read_csv(csv).name) if csv.exists() else set()
    if args.suite != "base":                           # round 2+: skip configs finished by any worker
        done |= set(load_results().get("name", []))
    print(f"worker {args.worker}/{args.nworkers}: {len(cfgs)} configs, {sum(c['name'] in done for c in cfgs)} done", flush=True)
    for c in cfgs:
        if c["name"] in done:
            continue
        if args.suite != "base":                       # round 2+: re-check finished / claimed before each config
            claim = OUT / "claims" / f"{c['name']}.claim"
            if c["name"] in set(load_results().get("name", [])) or claim.exists():
                continue
            claim.parent.mkdir(exist_ok=True)
            claim.write_text(f"worker {args.worker} csv {csv.name}")
        row = run_config(c, quick=args.quick)
        pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        print(f"{c['name']:<36} det AUPRC {row['det_auprc']:.3f} ({row['det_auprc_lo']:.3f}-{row['det_auprc_hi']:.3f}) "
              f"event AP {row['det_event_ap']:.3f} | ant {row['ant_auprc']:.3f} | {row['hp']} {row['hp_chosen']} "
              f"{'' if row['hp_consistent'] else 'INCONSISTENT'} | {row['minutes']}m", flush=True)


if __name__ == "__main__":
    main()
