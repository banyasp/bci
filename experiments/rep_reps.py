"""Representations of one viewer's fMRI (and the pupil member) for the representation study (rep_core.run).

All learned transforms are fitted in rep.fit(train_games) on those games only.
"""
import numpy as np
from scipy.linalg import eigh

from . import data as D
from . import fmri_data as F
from .rep_core import NS, SUBJ, TGT, atlas, window

P_A, P_R = 0, 6


def _cat(X, games):
    """{g: (14, T, R)} -> (14, sum T, R) concatenated over games, each game centred per viewer."""
    return np.concatenate([X[g] - X[g].mean(1, keepdims=True) for g in games], 1)


# ------------------------------------------------------------------ fixed (unlearned) inputs
class Identity:
    """Region time series, window T+p_a..T+p_r (the existing fMRI baseline)."""
    def __init__(self, at, p_a=P_A, p_r=P_R):
        self.at, self.p_a, self.p_r, self.hps = at, p_a, p_r, [None]

    def fit(self, games):
        return None

    def features(self, st, hp, g):
        return window(atlas(self.at)[g], self.p_a, self.p_r)


class Pupil:
    """Deployment-faithful pupil input of the fusion study (22 dims; experiments/fusion.pupil_input)."""
    hps = [None]

    def __init__(self):
        from . import fusion
        self._f = {g: np.stack([fusion.pupil_input(g, s) for s in SUBJ]).astype(np.float32) for g in D.GAMES}

    def fit(self, games):
        return None

    def features(self, st, hp, g):
        return self._f[g]


# ------------------------------------------------------------------ shared-signal spatial filters
def corrca(Xc, shrink=0.05):
    """Correlated component analysis (Parra et al. 2018 / Dmochowski 2012) on Xc (N, T, R), centred.
    Rw = sum_i Xi'Xi (within-viewer), Rb = (sum_{i != j} Xi'Xj) / (N - 1) (between-viewer).
    Filters V solve Rb v = rho Rw_shrunk v; rho = training inter-subject correlation of the component.
    Returns V (R, R) sorted by rho descending, rho, forward patterns A = Rw V (V'Rw V)^-1."""
    N_, _, R = Xc.shape
    Rw = np.einsum("itr,its->rs", Xc, Xc, optimize=True)
    S = Xc.sum(0)
    Rb = (S.T @ S - Rw) / (N_ - 1)
    Rw_s = (1 - shrink) * Rw + shrink * np.trace(Rw) / R * np.eye(R)
    rho, V = eigh(Rb, Rw_s)
    o = np.argsort(rho)[::-1]
    rho, V = rho[o], V[:, o]
    A = Rw @ V @ np.linalg.pinv(V.T @ Rw @ V)
    return V, rho, A


class CorrCA:
    """Project each viewer onto the top-K correlated components (spatial filters shared by all viewers that maximise
    inter-subject correlation on the training games), then window."""
    def __init__(self, at, Ks=(5, 10, 20, 40), shrink=0.05, p_a=P_A, p_r=P_R, deriv=False):
        self.at, self.hps, self.shrink, self.p_a, self.p_r, self.deriv = at, list(Ks), shrink, p_a, p_r, deriv

    def fit(self, games):
        V, rho, A = corrca(_cat(atlas(self.at), games), self.shrink)
        return dict(V=V, rho=rho, A=A)

    def features(self, st, K, g):
        Y = atlas(self.at)[g] @ st["V"][:, :K]                      # (14, T, K)
        if self.deriv:
            Y = np.concatenate([Y, np.diff(Y, axis=1, prepend=Y[:, :1])], 2)
        return window(Y, self.p_a, self.p_r)


class GroupPCA:
    """Spatial principal components of the training games' 14-viewer AVERAGE (the shared response); each viewer is
    projected onto the top-K group components."""
    def __init__(self, at, Ks=(5, 10, 20, 40), p_a=P_A, p_r=P_R):
        self.at, self.hps, self.p_a, self.p_r = at, list(Ks), p_a, p_r

    def fit(self, games):
        M = _cat(atlas(self.at), games).mean(0)
        M = M - M.mean(0)
        _, s, Vt = np.linalg.svd(M, full_matrices=False)
        return dict(V=Vt.T, var=s ** 2 / (s ** 2).sum())

    def features(self, st, K, g):
        return window(atlas(self.at)[g] @ st["V"][:, :K], self.p_a, self.p_r)


class SRM:
    """Deterministic shared response model (Chen et al. 2015): viewer-specific orthonormal maps W_i (R x K) and a
    shared time course S, minimising sum_i ||X_i - S W_i'||^2 on the training games (alternating Procrustes).
    A viewer's held-out data are projected with their own map: X_i W_i."""
    def __init__(self, at, Ks=(5, 10, 20, 40), iters=15, p_a=P_A, p_r=P_R):
        self.at, self.hps, self.iters, self.p_a, self.p_r = at, list(Ks), iters, p_a, p_r

    def fit(self, games):
        Xc = _cat(atlas(self.at), games)                            # (N, T, R)
        Mg = Xc.mean(0)
        _, _, Vt = np.linalg.svd(Mg - Mg.mean(0), full_matrices=False)
        out = {}
        for K in self.hps:
            Wm = [Vt[:K].T.copy() for _ in range(NS)]               # init: group PCA maps
            for _ in range(self.iters):
                S = np.mean([Xc[i] @ Wm[i] for i in range(NS)], 0)  # (T, K)
                for i in range(NS):
                    U, _, Vh = np.linalg.svd(Xc[i].T @ S, full_matrices=False)
                    Wm[i] = U @ Vh
            out[K] = np.stack(Wm)                                   # (N, R, K)
        return out

    def features(self, st, K, g):
        return window(np.einsum("itr,irk->itk", atlas(self.at)[g], st[K]), self.p_a, self.p_r)


class Stack:
    """Concatenate the features of several representations (each fitted on the same games). hps from the first."""
    def __init__(self, reps):
        self.reps = reps
        self.hps = reps[0].hps

    def fit(self, games):
        return [r.fit(games) for r in self.reps]

    def features(self, st, hp, g):
        return np.concatenate([self.reps[0].features(st[0], hp, g)] +
                              [r.features(s, r.hps[0], g) for r, s in zip(self.reps[1:], st[1:])], 2)


# ------------------------------------------------------------------ event-boundary / pattern-shift features (unlearned)
def pattern_shift(x, w):
    """x: (N, T, R). 1 - Pearson r between the mean spatial pattern over seconds t-w..t-1 and over t+1..t+w (edges
    clipped), per viewer and second: large when the multi-region pattern changes around t (event-boundary signal)."""
    N_, T, R = x.shape
    c = np.concatenate([np.zeros((N_, 1, R)), np.cumsum(x, 1)], 1)    # c[:, k] = sum x[:, :k]
    t = np.arange(T)
    a0, a1 = np.clip(t - w, 0, T), np.clip(t, 0, T)
    b0, b1 = np.clip(t + 1, 0, T), np.clip(t + 1 + w, 0, T)
    pre = (c[:, a1] - c[:, a0]) / np.maximum(a1 - a0, 1)[None, :, None]
    post = (c[:, b1] - c[:, b0]) / np.maximum(b1 - b0, 1)[None, :, None]
    pre = pre - pre.mean(2, keepdims=True)
    post = post - post.mean(2, keepdims=True)
    r = (pre * post).sum(2) / (np.linalg.norm(pre, axis=2) * np.linalg.norm(post, axis=2) + 1e-9)
    return (1 - r).astype(np.float32)


class Shift:
    """Pattern-shift time courses at scales ws (one column per scale), z-scored per viewer and game, then windowed.
    space: 'parcels' (all regions of the atlas) or a fitted CorrCA subspace of K components ('corrca')."""
    def __init__(self, at, ws=(2, 4, 8), space="parcels", K=20, p_a=P_A, p_r=P_R):
        self.at, self.ws, self.space, self.K, self.p_a, self.p_r = at, ws, space, K, p_a, p_r
        self.hps = [None]
        self._c = {}

    def fit(self, games):
        if self.space == "corrca":
            return corrca(_cat(atlas(self.at), games))[0][:, :self.K]
        return None

    def features(self, st, hp, g):
        k = (g, None if st is None else id(st))
        if k not in self._c:
            x = atlas(self.at)[g] if st is None else atlas(self.at)[g] @ st
            f = np.stack([pattern_shift(x, w) for w in self.ws], 2)
            f = (f - f.mean(1, keepdims=True)) / (f.std(1, keepdims=True) + 1e-9)
            if st is None:
                self._c = {kk: v for kk, v in self._c.items() if kk[1] is None}
            self._c[k] = f
        return window(self._c[k], self.p_a, self.p_r)


# ------------------------------------------------------------------ DVARS down-weighting of training seconds
class DvarsWeighted:
    """Wrap a representation: training sample weight x 1 / (1 + max(0, z - 1))^2, z = DVARS z-scored per viewer and
    game, taken as the max over the anchor's window seconds (a bad second anywhere in the window down-weights it)."""
    def __init__(self, rep, p_a=P_A, p_r=P_R):
        self.rep, self.hps, self.p_a, self.p_r = rep, rep.hps, p_a, p_r
        dv = F.dvars()
        self._w = {}
        for g, d in dv.items():                                     # first second of a run is NaN (no diff)
            d = np.where(np.isnan(d), np.nanmean(d, 1, keepdims=True), d)
            z = (d - d.mean(1, keepdims=True)) / (d.std(1, keepdims=True) + 1e-9)
            zw = window(z[..., None], p_a, p_r).max(2)
            self._w[g] = (1.0 / (1.0 + np.maximum(0, zw - 1)) ** 2).astype(np.float32)

    def fit(self, games):
        return self.rep.fit(games)

    def features(self, st, hp, g):
        return self.rep.features(st, hp, g)

    def weights(self, g):
        return self._w[g]


class GroupMean:
    """DIFFERENT TASK (multi-viewer): every viewer's input replaced by the 14-viewer average of the wrapped
    representation's features (= features of the averaged data for linear representations). Pooled scoring over 14
    identical copies gives the same per-event curve as scoring the average once."""
    def __init__(self, rep):
        self.rep, self.hps = rep, rep.hps

    def fit(self, games):
        return self.rep.fit(games)

    def features(self, st, hp, g):
        f = self.rep.features(st, hp, g)
        return np.broadcast_to(f.mean(0, keepdims=True), f.shape).copy()


class CorrCAPrior:
    """Top-K CorrCA components, each z-scored (per viewer and game) and multiplied by a fixed prior scale
    s_k = sqrt(rho_k / (1 - rho_k)) from the fold's training ISC (the shared-to-noise ratio of the component), then
    windowed. Used with a logistic regression WITHOUT input standardisation (rep_models.LogRegRaw), so the L2 penalty
    shrinks low-ISC components more: a soft, Wiener-like alternative to choosing K."""
    def __init__(self, at, Ks=(10, 20), shrink=0.05, p_a=P_A, p_r=P_R):
        self.at, self.hps, self.shrink, self.p_a, self.p_r = at, list(Ks), shrink, p_a, p_r

    def fit(self, games):
        V, rho, A = corrca(_cat(atlas(self.at), games), self.shrink)
        r = np.clip(rho, 1e-3, 0.999)
        return dict(V=V, s=np.sqrt(r / (1 - r)))

    def features(self, st, K, g):
        Y = atlas(self.at)[g] @ st["V"][:, :K]
        Y = (Y - Y.mean(1, keepdims=True)) / (Y.std(1, keepdims=True) + 1e-9) * st["s"][:K]
        return window(Y, self.p_a, self.p_r)
