"""Window inputs (p_a, p_r) and blurred targets for the anchored-window models.

A model's decision for second T (the "anchor") uses the pupil from seconds
T - p_a .. T + p_r (inclusive), so its input spans n = p_a + 1 + p_r seconds:
    tunnel vision   p_a = p_r = 0      (just second T)
    causal          p_a > 0, p_r = 0   (decision can be made at the end of second T)
    semi-causal     p_a > 0, p_r > 0   (decision is p_r seconds late)
Two input kinds:
    "feat3": Dylan's 3 features [peak - first, slope, AUC - first] computed on each 1 s chunk  -> 3n dims
    "raw20": the 20 Hz samples, minus the window's first sample                                  -> 20n dims
Windows that run past the clip edges are edge-padded.

Targets (see `targets`): seconds within B of an event are positive. Each positive second
gets a sample WEIGHT that decays with its distance d from the event (gaussian
exp(-d^2 / 2 sigma^2), or flat for "box"); the label itself stays 0/1. Everything else is
negative with weight 1. For causal windows (p_r = 0, including tunnel vision) credit only
extends BACKWARD (side="left": anchors T in [e - B, e]), so their window never contains
pupil from after the event: they test anticipation, not the response.

`zlevel_input`: a single statistic for the threshold baseline: mean pupil over the window
minus the mean of the 30 s before the window, divided by that baseline's SD.
"""
import numpy as np

from . import data as D


def _chunks(seq):
    return seq.x20.reshape(-1, D.HZ)            # (T, 20)


def _stack(F, p_a, p_r):
    """Rows T -> concatenation of F[T - p_a .. T + p_r], edge-padded. F: (T, k) -> (T, k * n)."""
    Tn = len(F)
    idx = np.clip(np.arange(Tn)[:, None] + np.arange(-p_a, p_r + 1)[None, :], 0, Tn - 1)
    return F[idx].reshape(Tn, -1)


def window_input(seq, kind, p_a, p_r):
    C = _chunks(seq)
    if kind == "feat3":
        return _stack(D._feat3_windows(C), p_a, p_r).astype(np.float32)
    if kind == "raw20":
        W = _stack(C, p_a, p_r)
        return (W - W[:, :1]).astype(np.float32)
    raise ValueError(kind)


def targets(game, scheme="gauss", B=3, sigma=1.5, shift=0, side="both"):
    """y (T,) 0/1 and w (T,) sample weights.
    scheme: "exact" (only the anchor second is positive), "box" (+-B, flat weight 1),
            "gauss" (+-B, weight exp(-d^2 / 2 sigma^2), so 1 at the anchor).
    side: "both" (anchors e-B .. e+B) or "left" (e-B .. e only: never credit an anchor after the event).
    shift: anchor = event time + shift (kept for completeness; the grid uses 0)."""
    Tg = D.T[game]
    pw = np.zeros(Tg)
    b = 0 if scheme == "exact" else B
    for e in D.EVENTS[game]:
        for d in range(-b, (b if side == "both" else 0) + 1):
            t = e + shift + d
            if 0 <= t < Tg:
                wt = np.exp(-d ** 2 / (2 * sigma ** 2)) if scheme == "gauss" else 1.0
                pw[t] = max(pw[t], wt)
    y = (pw > 0).astype(np.int8)
    w = np.where(y == 1, pw, 1.0)
    return y, w


def balance(y, w):
    """Rescale positive weights so positives and negatives carry equal total weight."""
    w = w.astype(np.float64).copy()
    pos = y == 1
    if pos.any():
        w[pos] *= w[~pos].sum() / w[pos].sum()
    return w / w.mean()


def zlevel_input(seq, p_a, p_r, base_s=30):
    """(T, 1): (mean over seconds T-p_a..T+p_r - mean of the base_s s before T-p_a) / SD of that baseline."""
    sec = seq.x20.reshape(-1, D.HZ)
    Tn = len(sec)
    out = np.zeros((Tn, 1), np.float32)
    for t in range(Tn):
        a, b = max(0, t - p_a), min(Tn, t + p_r + 1)
        base = seq.x20[max(0, a - base_s) * D.HZ: a * D.HZ]
        if len(base) < 5 * D.HZ:                   # under 5 s of history: no evidence
            continue
        out[t, 0] = (sec[a:b].mean() - base.mean()) / (base.std() + 1e-6)
    return out
