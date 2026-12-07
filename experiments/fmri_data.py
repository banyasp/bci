"""Loading the registered fMRI (data/fmri_registered/) and stimulus covariates, aligned to the event labels.

fMRI subject 07..20 is pupil subject "7".."20" (joined by id; pupil index i + 2 in the old lumreg_v1 arrays, i in the raw ones).
"""
import numpy as np
import pandas as pd

from . import data as D

ROOT = D.REPO / "data" / "fmri_registered"
ATLASES = ["hyp6", "yeo7", "yeo17", "ho69", "schaefer215"]
HO_EXCLUDE = [48, 49, 50, 59, 60, 61]          # white matter, ventricles, leftover cortex: not regions
SUBJECTS = [str(s) for s in np.load(ROOT / "subjects.npy")]


def names(atlas):
    n = [str(x) for x in np.load(ROOT / atlas / "names.npy", allow_pickle=True)]
    return [x for i, x in enumerate(n) if not (atlas == "ho69" and i in HO_EXCLUDE)]


def load(atlas):
    """{game: (14, T, R) float32}, with ho69's non-regions dropped."""
    out = {}
    for g in D.GAMES:
        x = np.load(ROOT / atlas / f"timeseries_game{g}.npy").astype(np.float32)
        if atlas == "ho69":
            x = np.delete(x, HO_EXCLUDE, axis=2)
        out[g] = x
    return out


def dvars():
    return {g: np.load(ROOT / "dvars" / f"game{g}.npy").astype(np.float32) for g in D.GAMES}


def gm_game(g):
    """(14, T, 7565) float32 grey-matter voxels (NaN outside a subject's field of view)."""
    return np.load(ROOT / "gm6mm" / f"timeseries_game{g}.npy").astype(np.float32)


def gm_coords():
    return np.load(ROOT / "gm6mm" / "coords.npy")


def covariates():
    """{game: DataFrame(time_s, luminance, motion, t_frac, remaining)} per second, z-scored within game."""
    df = pd.read_csv(D.REPO / "g1_per_second_9games.csv")
    out = {}
    for g in D.GAMES:
        d = df[df.game == g].sort_values("time_s").iloc[:D.T[g]].reset_index(drop=True)
        o = pd.DataFrame({"time_s": d.time_s, "t_frac": d.time_s / D.T[g], "remaining": d.game_remaining_s})
        for c in ("luminance", "motion"):
            v = d[c].astype(float).interpolate().bfill().ffill().to_numpy()
            o[c] = (v - v.mean()) / (v.std() + 1e-9)
        out[g] = o
    return out


def hrf(n=25):
    """Canonical double-gamma HRF at 1 Hz (SPM shape), unit sum."""
    from scipy.stats import gamma
    t = np.arange(n, dtype=float)
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6
    return h / h.sum()


def pupil_1hz():
    """{game: (14, T)} pupil averaged within each second, for the 14 fMRI subjects (joined by subject id)."""
    seqs = D.load_sequences("individual")
    by = {(s.game, s.subject): s.x20.reshape(-1, D.HZ).mean(1) for s in seqs}
    return {g: np.stack([by[(g, str(int(s)))] for s in SUBJECTS]) for g in D.GAMES}


def stimulus_design(g, cov=None, h=None):
    """(T, 5) nuisance regressors for game g: HRF-convolved luminance, motion and their absolute first differences
    (cuts / sudden changes), plus a constant. Uses only the video, never the labels."""
    cov = cov or covariates()
    h = hrf() if h is None else h
    c = cov[g]
    cols = []
    for v in (c.luminance.to_numpy(), c.motion.to_numpy()):
        d = np.abs(np.diff(v, prepend=v[0]))
        for s in (v, d):
            z = np.convolve(s, h)[:len(s)]
            cols.append((z - z.mean()) / (z.std() + 1e-9))
    return np.column_stack(cols + [np.ones(len(c))])


def residualize(X, cov=None):
    """{game: (S, T, R)} -> same with the stimulus design regressed out of every subject x region series (per game)."""
    cov = cov or covariates()
    h = hrf()
    out = {}
    for g, x in X.items():
        Z = stimulus_design(g, cov, h)
        beta, *_ = np.linalg.lstsq(Z, x.transpose(1, 0, 2).reshape(x.shape[1], -1), rcond=None)
        r = x.transpose(1, 0, 2).reshape(x.shape[1], -1) - Z @ beta
        r = r.reshape(x.shape[1], x.shape[0], x.shape[2]).transpose(1, 0, 2)
        out[g] = ((r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-9)).astype(np.float32)
    return out


def stimulus_inputs(g, cov=None):
    """(T, 4) raw per-second stimulus inputs allowed by the protocol: luminance, motion and their absolute changes."""
    cov = cov or covariates()
    c = cov[g]
    cols = []
    for v in (c.luminance.to_numpy(), c.motion.to_numpy()):
        cols += [v, np.abs(np.diff(v, prepend=v[0]))]
    return np.column_stack(cols).astype(np.float32)
