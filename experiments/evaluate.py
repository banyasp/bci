"""Splits, event-level scoring and bootstrap error bars.

Scoring is always against the SAME window (SCORE_PRE..SCORE_POST around each event, or another
fixed `win=(pre, post)` passed explicitly, e.g. the anticipation window (3, 0)),
regardless of the label window a model was trained with, so label-window ablations
are compared fairly.

Event-level metrics (per sequence, pooled):
  - a second is "on" if score > threshold; detections = runs of "on" seconds, merged
    across gaps of <= MERGE_GAP_S seconds
  - an event is HIT if any "on" second falls in its scoring window  (ANY rule)
  - a detection is a FALSE ALARM if it overlaps no event's scoring window
  - recall = hits / events, precision = true detections / detections, F1, FA per minute
The threshold is chosen on the validation games (max event F1) and applied to test.
"""
import itertools

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from . import data as D

SCORE_PRE, SCORE_POST = 2, 5
MERGE_GAP_S = 2
BLOCK_S = 30          # bootstrap block length (blocks shared across subjects)
N_BOOT = 500


# ------------------------------------------------------------------ splits
def outer_folds():
    """Yield (test_game, val_games, train_games). Validation = 2 games with >= 5 events,
    as close as possible to a quarter of the remaining events."""
    for test in D.GAMES:
        rest = [g for g in D.GAMES if g != test]
        target = 0.25 * sum(D.N_EVENTS[g] for g in rest)
        cands = [p for p in itertools.combinations(rest, 2)
                 if all(D.N_EVENTS[g] > 0 for g in p) and sum(D.N_EVENTS[g] for g in p) >= 5]
        val = min(cands, key=lambda p: (abs(sum(D.N_EVENTS[g] for g in p) - target), p))
        yield test, list(val), [g for g in rest if g not in val]


# ------------------------------------------------------------------ event scoring
def _runs(on):
    """Start/end (inclusive) of runs of True, merging gaps <= MERGE_GAP_S."""
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return []
    runs, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > MERGE_GAP_S + 1:
            runs.append((s, prev))
            s = i
        prev = i
    runs.append((s, prev))
    return runs


def event_counts(game, score, thr, win=(SCORE_PRE, SCORE_POST)):
    """Per-second event bookkeeping for one sequence at one threshold."""
    on = score > thr
    Tg = len(score)
    wins = [(max(0, e - win[0]), min(Tg - 1, e + win[1])) for e in D.EVENTS[game]]
    hits = [(e, bool(on[a:b + 1].any())) for e, (a, b) in zip(D.EVENTS[game], wins)]
    dets = []
    for s, t in _runs(on):
        true = any(s <= b and t >= a for a, b in wins)
        dets.append((s, true))
    return hits, dets


def summarize(hits, dets, minutes):
    n_ev = len(hits)
    n_hit = sum(h for _, h in hits)
    n_det = len(dets)
    n_true = sum(t for _, t in dets)
    rec = n_hit / n_ev if n_ev else np.nan
    prec = n_true / n_det if n_det else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return dict(recall=rec, precision=prec, f1=f1, fa_per_min=(n_det - n_true) / minutes)


def choose_threshold(val_preds, win=(SCORE_PRE, SCORE_POST)):
    """val_preds: list of (game, score (T,)). Threshold maximizing pooled event F1 on validation."""
    allsc = np.concatenate([s for _, s in val_preds])
    cands = np.unique(np.quantile(allsc, np.linspace(0.5, 0.995, 60)))
    minutes = len(allsc) / 60
    best, best_thr = -1, cands[-1]
    for thr in cands:
        H, Dt = [], []
        for g, s in val_preds:
            h, d = event_counts(g, s, thr, win)
            H += h
            Dt += d
        f1 = summarize(H, Dt, minutes)["f1"]
        if f1 > best:
            best, best_thr = f1, thr
    return best_thr


def recall_at_fa(preds, fa_target=1.0, win=(SCORE_PRE, SCORE_POST)):
    """Threshold-free event metric: best recall with FA/min <= fa_target, sweeping a common threshold."""
    allsc = np.concatenate([s for _, _, s in preds])
    minutes = len(allsc) / 60
    best = 0.0
    for thr in np.unique(np.quantile(allsc, np.linspace(0.3, 0.999, 80))):
        H, Dt = [], []
        for g, _, s in preds:
            h, d = event_counts(g, s, thr, win)
            H += h
            Dt += d
        m = summarize(H, Dt, minutes)
        if m["fa_per_min"] <= fa_target:
            best = max(best, m["recall"])
    return best


# ------------------------------------------------------------------ full evaluation + bootstrap
def evaluate(test_preds, thresholds, seed=0, win=(SCORE_PRE, SCORE_POST)):
    """test_preds: list of (game, subject, score (T,)) pooled over outer folds.
    thresholds: dict game -> threshold chosen in that game's fold.
    Returns point estimates and 95% bootstrap CIs (blocks of BLOCK_S s, shared across subjects)."""
    y_sc = [D.labels(g, *win) for g, _, _ in test_preds]
    s_all = np.concatenate([s for _, _, s in test_preds])
    y_all = np.concatenate(y_sc)

    # per-block bookkeeping
    blocks = {}   # (game, block) -> dict of lists
    for (g, _, s), y in zip(test_preds, y_sc):
        hits, dets = event_counts(g, s, thresholds[g], win)
        bidx = np.arange(len(s)) // BLOCK_S
        for b in np.unique(bidx):
            B = blocks.setdefault((g, b), dict(s=[], y=[], hits=[], dets=[], sec=0))
            m = bidx == b
            B["s"].append(s[m])
            B["y"].append(y[m])
            B["sec"] += int(m.sum())
        for e, h in hits:
            blocks[(g, e // BLOCK_S)]["hits"].append((e, h))
        for st, tr in dets:
            blocks[(g, st // BLOCK_S)]["dets"].append((st, tr))
    keys = list(blocks)

    def metrics(sel):
        H = [h for k in sel for h in blocks[k]["hits"]]
        Dt = [d for k in sel for d in blocks[k]["dets"]]
        minutes = sum(blocks[k]["sec"] for k in sel) / 60
        out = summarize(H, Dt, minutes)
        s = np.concatenate([x for k in sel for x in blocks[k]["s"]])
        y = np.concatenate([x for k in sel for x in blocks[k]["y"]])
        out["auprc"] = average_precision_score(y, s) if y.any() else np.nan
        out["auroc"] = roc_auc_score(y, s) if 0 < y.mean() < 1 else np.nan
        return out

    point = metrics(keys)
    point["auprc_lift"] = point["auprc"] / y_all.mean()
    point["recall_at_1fa"] = recall_at_fa(test_preds, 1.0, win)
    rng = np.random.default_rng(seed)
    boots = [metrics([keys[i] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(N_BOOT)]
    res = dict(point)
    for k in ("recall", "precision", "f1", "fa_per_min", "auprc", "auroc"):
        v = np.array([b[k] for b in boots], float)
        res[f"{k}_lo"], res[f"{k}_hi"] = np.nanpercentile(v, [2.5, 97.5])
    res["base_rate"] = y_all.mean()
    return res
