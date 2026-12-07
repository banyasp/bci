"""Event definitions, training targets and target-agnostic scoring for the "what should the model detect" stream.

Event sets (one time per WP update in possessions.csv; `play` is the play flag of that second, empty for the 57 updates
that carry no play flag, e.g. rebounds / clock):
    main   |dWP| >= 0.10                                  40   (the project's target; data.EVENTS at the default threshold)
    ge05   |dWP| >= 0.05                                  94
    all    every WP update                                260
    typed  updates with a play flag                       203
    fg     field goals: 2 pt, 3 pt, 2 pt dunk            117
    noft   typed plays except free throws                 143
    small  updates with |dWP| < 0.10 (sub-threshold)      220
    mainvis  main events that are not free throws          34   (evaluation only: "visible" big swings)
Each event carries its size |dWP| (used by the graded targets).

Training targets (per second t of a game), all built from the Gaussian blur of PROTOCOL.md section 2 (B = 3 s,
sigma = 1.5 s, both sides): b_e(t) = exp(-(t - e)^2 / 2 sigma^2) for |t - e| <= 3.
    hard:<set>        p(t) = 1 if t is within 3 s of an event of <set>; weight w(t) = max_e b_e(t) (1 off-target)
    wsize:<set>       as hard, but each event's blur is scaled by s_e = min(1, |dWP_e| / 0.10): w(t) = max_e s_e b_e(t)
                      (small plays are weak positives)
    soft:<set>        soft label p(t) = s_e of the nearest event; the second enters the loss as a positive with weight
                      b(t) p(t) and as a negative with weight b(t) (1 - p(t)) (small plays are mostly negatives);
                      seconds near no event: negative, weight 1
    hardneg<k>:<set>  main target, but negatives within 3 s of a <set> event that is not a main event get weight k
Classes are always rebalanced to equal total weight (positive mass sum w p = negative mass sum w (1 - p)).

Scoring: `curves_ev` is nested.curves with the event set as an argument (identical code path; checked against
nested.curves for the main set in tgt_check.py).
"""
import numpy as np
import pandas as pd

from . import data as D
from . import evaluate as E
from . import nested as N

assert D.EVENT_MIN == 0.10, "run the target stream at the default threshold (E590_EVENT_MIN unset)"

POSS = pd.read_csv(D.REPO / "possessions.csv")
POSS["play"] = POSS["play"].fillna("")
B, SIGMA = N.TARGET["B"], N.TARGET["sigma"]

SET_DEF = {
    "main": lambda p: p.abs_dwp >= 0.10 - 1e-9,
    "ge05": lambda p: p.abs_dwp >= 0.05 - 1e-9,
    "all": lambda p: p.abs_dwp >= 0,
    "typed": lambda p: p.play != "",
    "fg": lambda p: p.play.isin(["2 pt", "3 pt", "2 pt, dunk"]),
    "noft": lambda p: (p.play != "") & (p.play != "free throw"),
    "small": lambda p: p.abs_dwp < 0.10 - 1e-9,
    "mainvis": lambda p: (p.abs_dwp >= 0.10 - 1e-9) & (p.play != "") & (p.play != "free throw"),   # 34: main, no FT
}


def event_set(name):
    """{game: (times int array, sizes |dWP| array)}"""
    if name in SET_DEF:
        m = SET_DEF[name](POSS)
    elif name.startswith("ge"):                     # ge<NN>: |dWP| >= NN / 100 (threshold sweeps)
        m = POSS.abs_dwp >= int(name[2:]) / 100 - 1e-9
    else:
        raise KeyError(name)
    return {g: (POSS[m & (POSS.game == g)].time_s.to_numpy(int), POSS[m & (POSS.game == g)].abs_dwp.to_numpy(float))
            for g in D.GAMES}


def event_times(name):
    return {g: t for g, (t, _) in event_set(name).items()}


assert all(np.array_equal(np.sort(event_times("main")[g]), np.sort(D.EVENTS[g])) for g in D.GAMES)


def _blur(Tg, times, scale=None):
    """(T,) max over events of scale_e * b_e(t), and (T,) index of the event giving that max (-1 if none)."""
    out, arg = np.zeros(Tg), np.full(Tg, -1)
    for i, e in enumerate(times):
        for d in range(-B, B + 1):
            t = e + d
            if 0 <= t < Tg:
                v = np.exp(-d ** 2 / (2 * SIGMA ** 2)) * (1.0 if scale is None else scale[i])
                if v > out[t]:
                    out[t], arg[t] = v, i
    return out, arg


def target(game, spec):
    """(p, w) per second: p = probability-of-positive label in [0, 1], w = weight (before balancing)."""
    kind, name = spec.split(":")
    Tg = D.T[game]
    times, sizes = event_set(name)[game]
    s = np.minimum(1.0, sizes / 0.10)
    if kind == "hard":
        b, _ = _blur(Tg, times)
        return (b > 0).astype(float), np.where(b > 0, b, 1.0)
    if kind == "wsize":
        b, _ = _blur(Tg, times, s)
        return (b > 0).astype(float), np.where(b > 0, b, 1.0)
    if kind == "soft":
        b, arg = _blur(Tg, times)            # nearest-by-blur event gives the label strength
        p = np.where(arg >= 0, s[np.maximum(arg, 0)], 0.0)
        return p, np.where(b > 0, b, 1.0)
    if kind.startswith("hardneg"):
        k = float(kind[7:])
        mt = event_times("main")[game]
        bm, _ = _blur(Tg, mt)
        other = times[~np.isin(times, mt)]
        bo, _ = _blur(Tg, other)
        w = np.where(bm > 0, bm, np.where(bo > 0, k, 1.0))
        return (bm > 0).astype(float), w
    raise ValueError(spec)


def sel_labels(game, name):
    """Binary per-second labels used for inner-loop selection (per-second AUPRC): within 3 s of an event of `name`."""
    b, _ = _blur(D.T[game], event_times(name)[game])
    return (b > 0).astype(np.int8)


def expand(X, p, w):
    """Soft labels -> duplicated rows: (X, y, w) with every 0 < p < 1 row split into a positive and a negative."""
    pos, neg = p > 0, p < 1
    Xd = np.concatenate([X[pos], X[neg]])
    y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
    wd = np.r_[(w * p)[pos], (w * (1 - p))[neg]]
    keep = wd > 0
    wd = wd[keep]
    y = y[keep]
    wd[y == 1] *= wd[y == 0].sum() / wd[y == 1].sum()          # balance classes
    return Xd[keep], y, wd / wd.mean()


# ------------------------------------------------------------------ scoring on any event set
def curves_ev(preds, win, events):
    """nested.curves with an explicit event set {game: times}."""
    def lab(g):
        y = np.zeros(D.T[g], np.int8)
        for e in events[g]:
            y[max(0, e - win[0]): e + win[1] + 1] = 1
        return y
    ylab = {g: lab(g) for g in D.GAMES}
    cum = {g: np.r_[0, np.cumsum(ylab[g])] for g in D.GAMES}
    secs = sum(len(r) for _, r in preds)
    keys = ("recall", "precision", "fa_min", "recall_chunk", "precision_chunk", "fa_min_chunk", "sec_recall", "sec_precision")
    out = {k: [] for k in keys}
    for a in N.ALERTS:
        h = n_ev = n_al = n_true = h_c = n_al_c = n_true_c = tp = fl = pos = 0
        for g, r in preds:
            on = r <= a
            ev = events[g]
            y = ylab[g]
            n_ev += len(ev)
            al = N.alarm_onsets(on)
            n_al += len(al)
            n_true += int(y[al].sum()) if len(al) else 0
            ind = np.zeros(len(on), bool)
            ind[al] = True
            h += sum(bool(ind[max(0, e - win[0]): e + win[1] + 1].any()) for e in ev)
            h_c += sum(bool(on[max(0, e - win[0]): e + win[1] + 1].any()) for e in ev)
            n, t = N._alarm_counts(on, cum[g])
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


def at_recall(c, r0=0.5):
    """(precision, FA/min) at the operating point with the highest precision among those with recall >= r0."""
    ok = [(p, -fa) for r, p, fa in zip(c["recall"], c["precision"], c["fa_min"]) if r is not None and p is not None and r >= r0]
    if not ok:
        return np.nan, np.nan
    p, nfa = max(ok)
    return p, -nfa


def summary(preds, events):
    """Headline numbers of one prediction set against one event set. preds: list of (game, alert-rate array)."""
    det = curves_ev(preds, N.WINS["det"], events)
    ant = curves_ev(preds, N.WINS["ant"], events)
    p50, fa50 = at_recall(det)
    return dict(ap=N.event_ap(det), ap_ant=N.event_ap(ant), ap_chunk=N.event_ap(det, "_chunk"), p_r50=p50, fa_r50=fa50), det


def random_preds(n_view=14, seed=0):
    """Alert rates of a random detector (iid uniform per second), same viewers x games as the models."""
    rng = np.random.default_rng(seed)
    return [(g, rng.random(D.T[g])) for g in D.GAMES for _ in range(n_view)]


def random_summary(events, seeds=(0, 1, 2, 3, 4)):
    rows = [summary(random_preds(seed=s), events)[0] for s in seeds]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def load_preds_file(path):
    """{(game, subject): alert rate} from a *_seed0.npz written by any nested-CV runner (score = -alert rate)."""
    z = np.load(path)
    return {(int(g), str(s)): -z[f"score_{i}"] for i, (g, s) in enumerate(zip(z["games"], z["subjects"]))}


def boot_ap(A, B, events, n_boot=300, seed=0, win=None):
    """Paired bootstrap of event AP(A) - AP(B) against an event set (as experiments/paired_v2, any event set).
    A, B: {(game, subject): alert rate}. Units: games (9, coarse) and viewers (14, games fixed).
    Returns dict(diff, A, B, game=(lo, hi, P(diff <= 0)), viewer=(lo, hi, P(diff <= 0)))."""
    win = win or N.WINS["det"]
    keys = sorted(set(A) & set(B))
    viewers = sorted({s for _, s in keys})

    def ap(ks, P):
        return N.event_ap(curves_ev([(g, P[g, s]) for g, s in ks], win, events))

    out = dict(diff=ap(keys, A) - ap(keys, B), A=ap(keys, A), B=ap(keys, B))
    rng = np.random.default_rng(seed)
    for unit in ("game", "viewer"):
        bs = []
        for _ in range(n_boot):
            if unit == "game":
                sel = rng.choice(D.GAMES, len(D.GAMES))
                if not any(len(events[g]) for g in sel):
                    continue
                ks = [(g, s) for gg in sel for (g, s) in keys if g == gg]
            else:
                sel = rng.choice(viewers, len(viewers))
                ks = [(g, s) for ss in sel for (g, s) in keys if s == ss]
            bs.append(ap(ks, A) - ap(ks, B))
        bs = np.array(bs)
        out[unit] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float((bs <= 0).mean()))
    return out


# ------------------------------------------------------------------ sensitivity: onset-only alarm rule
def _onsets(on, gap=2):
    """Alarm = first second of each above-threshold run (runs separated by <= gap s are merged): a detector that stays
    on raises ONE alarm, however long it stays on (no re-arming while it is on)."""
    idx = np.flatnonzero(on)
    if not len(idx):
        return idx
    return idx[np.r_[True, np.diff(idx) > gap + 1]]


def ap_onset(preds, win, events):
    """Event AP under the onset-only rule (hit = an onset in [e - win[0], e + win[1]]; real = onset in some window)."""
    rec, prec = [], []
    for a in N.ALERTS:
        h = n_ev = n_al = n_true = 0
        for g, r in preds:
            al = _onsets(r <= a)
            ev = events[g]
            y = np.zeros(len(r), bool)
            for e in ev:
                y[max(0, e - win[0]): e + win[1] + 1] = True
            n_ev += len(ev)
            n_al += len(al)
            n_true += int(y[al].sum()) if len(al) else 0
            h += sum(bool(((al >= e - win[0]) & (al <= e + win[1])).any()) for e in ev)
        rec.append(h / n_ev if n_ev else None)
        prec.append(n_true / n_al if n_al else None)
    return N.event_ap({"recall": rec, "precision": prec})
