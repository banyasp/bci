"""Data loading, targets and input representations for the pupil event-detection ablations.

Unit of data = one sequence = one subject watching one game (or, for the group arm,
the 15-subject average for one game). All per-second quantities are indexed by
second t = 0..T-1 of the clip. "Causal" inputs for second t use pupil data up to the
end of second t, i.e. samples [.., (t+1)*20).
"""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
GAMES = list(range(1, 10))
HZ = 20
BAD_SUBJECTS = ["1"]          # pupil subject "1": mostly missing, flat-zero filled (only in the lumreg_v1 arrays)
# Pupil arrays. Default "raw": Dylan's 2026-12-06 arrays in data/processed (no luminance regression; 14 subjects
# "7".."20", the fMRI subjects, same order). E590_PUPIL=lumreg_v1 loads the earlier arrays (luminance regressed out by
# one same-instant OLS per subject x game; 16 subjects incl. "1" and "4"), kept in data/processed_lumreg_v1, to
# reproduce every result produced before 2026-12-06 ~11:15.
PUPIL_VERSION = os.environ.get("E590_PUPIL", "raw")
PUPIL_RAW = PUPIL_VERSION == "raw"
PUPIL_DIR = REPO / ("data/processed" if PUPIL_RAW else f"data/processed_{PUPIL_VERSION}")

_poss = pd.read_csv(REPO / "possessions.csv")
_per_sec = pd.read_csv(REPO / "g1_per_second_9games.csv").sort_values(["game", "time_s"])
# Main target: |dWP| >= 0.10 (possessions.csv "event" column). E590_EVENT_MIN=0.05 switches every module to the secondary
# target (swings >= 5 points) and EVENT_TAG suffixes the results folders that read it (fmri_nested, fusion).
EVENT_MIN = float(os.environ.get("E590_EVENT_MIN", "0.10"))
EVENT_TAG = "" if EVENT_MIN == 0.10 else f"_ge{int(round(EVENT_MIN * 100)):02d}"
_is_event = (_poss.event == 1) if EVENT_MIN == 0.10 else (_poss.abs_dwp >= EVENT_MIN)
EVENTS = {g: _poss[(_poss.game == g) & _is_event].time_s.to_numpy(int) for g in GAMES}
T = {g: int(_per_sec[_per_sec.game == g].time_s.max()) + 1 for g in GAMES}
N_EVENTS = {g: len(EVENTS[g]) for g in GAMES}


@dataclass
class Seq:
    game: int
    subject: str            # subject id, or "group"
    x20: np.ndarray         # (T*20,) pupil at 20 Hz


def load_sequences(arm="individual"):
    """arm='individual': one Seq per (subject, game), bad subjects dropped.
       arm='group': one Seq per game = average over the remaining subjects."""
    ids = [str(x) for x in np.load(PUPIL_DIR / "subject_ids.npy")]
    keep = [i for i, s in enumerate(ids) if s not in BAD_SUBJECTS]
    seqs = []
    for g in GAMES:
        p = np.load(PUPIL_DIR / f"pupil_game{g}.npy")[keep].astype(np.float32)
        if arm == "group":
            seqs.append(Seq(g, "group", p.mean(0)))
        else:
            seqs += [Seq(g, ids[i], p[k]) for k, i in enumerate(keep)]
    return seqs


def labels(game, pre, post):
    """(T,) 0/1: 1 for seconds t with e-pre <= t <= e+post for some event e."""
    y = np.zeros(T[game], np.int8)
    for e in EVENTS[game]:
        y[max(0, e - pre): e + post + 1] = 1
    return y


# ------------------------------------------------------------------ representations
def downsample(x20, hz):
    return x20.reshape(-1, HZ // hz).mean(1)


def _windows(q, hz, L, lead=0):
    """(T, L*hz) trailing windows ending at the end of second t+lead; edge-padded."""
    n = len(q) // hz
    w = L * hz
    pad = np.r_[np.full(w, q[0]), q, np.full(lead * hz, q[-1])]
    ends = (np.arange(n) + 1 + lead) * hz + w        # index into pad (exclusive)
    idx = ends[:, None] - w + np.arange(w)[None, :]
    return pad[idx]


def rep_trace(seq, hz=2, L=5, deriv=False, lead=0):
    """Downsampled trace over the last L s: [window - last value, last value] (+ first differences)."""
    W = _windows(downsample(seq.x20, hz), hz, L, lead)
    parts = [W - W[:, -1:], W[:, -1:]]
    if deriv:
        parts.append(np.diff(W, axis=1) * hz)
    return np.concatenate(parts, 1).astype(np.float32)


def _feat3_windows(W):
    """Dylan's 5 s window features on rows of W (n, 100 samples @20 Hz): [peak, slope, auc]."""
    rel = W - W[:, :1]
    t = np.arange(W.shape[1]) / HZ
    tc = t - t.mean()
    slope = ((W - W.mean(1, keepdims=True)) * tc).sum(1) / (tc ** 2).sum()
    auc = getattr(np, "trapezoid", getattr(np, "trapz", None))(rel, dx=1.0 / HZ, axis=1)
    return np.stack([rel.max(1), slope, auc], 1)


def rep_feat3(seq, nwin=1, lead=0):
    """Dylan's 3 features for the 5 s window ending at second t (and at t-1, ..., t-nwin+1)."""
    W = _windows(seq.x20, HZ, 5, lead)               # (T, 100)
    F = _feat3_windows(W)
    stack = [F] + [np.r_[np.repeat(F[:1], k, 0), F[:-k]] for k in range(1, nwin)]
    return np.concatenate(stack, 1).astype(np.float32)


def rep_time(seq):
    """Baseline: position in the clip only (no brain data)."""
    g = seq.game
    t = np.arange(T[g])
    rem = _per_sec[_per_sec.game == g].game_remaining_s.to_numpy(float)
    return np.stack([t, t / T[g], rem], 1).astype(np.float32)


def rep_stimulus(seq, L=5):
    """Baseline: on-screen motion and luminance over the last L s (no brain data)."""
    ps = _per_sec[_per_sec.game == seq.game]
    cols = []
    for c in ("motion", "luminance"):
        v = ps[c].to_numpy(float)
        v = (v - v.mean()) / v.std()
        cols.append(_windows(v, 1, L))
    return np.concatenate(cols, 1).astype(np.float32)


REPS = {"trace": rep_trace, "feat3": rep_feat3, "time": rep_time, "stimulus": rep_stimulus}


def rep_time_plus(seq, base="feat3", **kw):
    """Clock + pupil: does the pupil add information beyond position in the game?"""
    return np.concatenate([rep_time(seq), REPS[base](seq, **kw)], 1)


REPS["time_plus"] = rep_time_plus


def build_xy(seqs, rep, rep_kw, pre, post):
    """Per-second design: list of (X (T, D), y (T,)) per sequence."""
    return [(REPS[rep](s, **rep_kw), labels(s.game, pre, post)) for s in seqs]


def sequence_input(seq, hz):
    """(T*hz, 2) sequence-model input: [value, first difference] at hz."""
    q = downsample(seq.x20, hz)
    return np.stack([q, np.r_[0.0, np.diff(q)] * hz], 1).astype(np.float32)
