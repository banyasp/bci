"""Models that accept per-sample weights (the blurred-target scheme).

All share: m.fit(Xtr, ytr, wtr, Xva, yva_score); m.score(X) -> (n,) higher = more event-like.
Weights already include class balancing (windowed.balance), so no model adds its own.
Hyperparameters (C for the SVMs / logreg, early stopping for the MLP) are chosen on
validation AUPRC against the fixed scoring labels.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

torch.set_num_threads(2)


def _auprc(y, s):
    return average_precision_score(y, s) if y.any() else 0.0


class WLinear:
    """logreg | svm_linear | svm_rbf (Nystroem RBF features, 300 components, gamma = 1/D on standardized X).
    sample_weight scales each point's contribution to the loss, which for an SVM is the same as
    giving that point its own C (a near-miss positive pulls on the margin less than an exact hit)."""
    def __init__(self, kind, C_grid=(0.001, 0.01, 0.1, 1.0), seed=0):
        self.kind, self.C_grid, self.seed = kind, C_grid, seed

    def fit(self, Xtr, ytr, wtr, Xva, yva):
        self.sc = StandardScaler().fit(Xtr)
        Z, Zv = self.sc.transform(Xtr), self.sc.transform(Xva)
        self.feat = None
        if self.kind == "svm_rbf":
            self.feat = Nystroem(gamma=1.0 / Z.shape[1], n_components=300, random_state=self.seed).fit(Z)
            Z, Zv = self.feat.transform(Z), self.feat.transform(Zv)
        best = -1
        for C in self.C_grid:
            clf = (LogisticRegression(C=C, max_iter=3000) if self.kind == "logreg"
                   else LinearSVC(C=C, max_iter=20000))
            clf.fit(Z, ytr, sample_weight=wtr)
            a = _auprc(yva, clf.decision_function(Zv))
            if a > best:
                best, self.clf, self.C = a, clf, C
        return self

    def score(self, X):
        Z = self.sc.transform(X)
        if self.feat is not None:
            Z = self.feat.transform(Z)
        return self.clf.decision_function(Z)


class WMLP:
    """D -> 5 -> 3 -> 1 MLP, weighted BCE, Adam, early stopping on validation AUPRC."""
    def __init__(self, hidden=(5, 3), seed=0, max_epochs=400, lr=1e-2, wd=1e-3, patience=50, eval_every=5):
        self.hidden, self.seed, self.max_epochs, self.lr, self.wd, self.patience = hidden, seed, max_epochs, lr, wd, patience
        self.eval_every = eval_every

    def fit(self, Xtr, ytr, wtr, Xva, yva):
        torch.manual_seed(self.seed)
        self.sc = StandardScaler().fit(Xtr)
        X = torch.tensor(self.sc.transform(Xtr), dtype=torch.float32)
        y = torch.tensor(ytr, dtype=torch.float32)
        w = torch.tensor(wtr, dtype=torch.float32)
        Xv = None if Xva is None else torch.tensor(self.sc.transform(Xva), dtype=torch.float32)
        layers, d = [], X.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, 1))
        lossf = nn.BCEWithLogitsLoss(reduction="none")
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_state, bad = -1, None, 0
        self.best_epoch = self.max_epochs
        for ep in range(self.max_epochs):
            self.net.train()
            for idx in torch.randperm(len(X)).split(1024):
                opt.zero_grad()
                l = (lossf(self.net(X[idx]).squeeze(1), y[idx]) * w[idx]).sum() / w[idx].sum()
                l.backward()
                opt.step()
            if Xva is None:                              # fixed epoch count (final refit, no validation)
                continue
            if (ep + 1) % self.eval_every == 0:
                self.net.eval()
                with torch.no_grad():
                    a = _auprc(yva, self.net(Xv).squeeze(1).numpy())
                if a > best:
                    best, best_state, bad = a, copy.deepcopy(self.net.state_dict()), 0
                    self.best_epoch = ep + 1
                else:
                    bad += self.eval_every
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def score(self, X):
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor(self.sc.transform(X), dtype=torch.float32)).squeeze(1).numpy()


class WMLPEnsemble:
    """Average of several WMLPs that differ only in seed (each early-stops on its own).
    Averaging smooths out the noisy stopping point that one seed gets from a small validation set."""
    def __init__(self, seeds=(0, 1, 2, 3, 4), **kw):
        self.seeds, self.kw = seeds, kw

    def fit(self, Xtr, ytr, wtr, Xva, yva):
        self.members = [WMLP(seed=s, **self.kw).fit(Xtr, ytr, wtr, Xva, yva) for s in self.seeds]
        self.epochs = [m.best_epoch for m in self.members]
        self.C = float(np.median(self.epochs))          # logged in the grid's hparam column
        return self

    def score(self, X):
        return np.mean([m.score(X) for m in self.members], 0)


class RVM:
    """Relevance Vector Machine classifier (Tipping 2001), with per-sample likelihood weights.

    Same functional form as a kernel SVM, f(x) = w0 + sum_j w_j k(x, c_j), but Bayesian:
    each weight w_j gets its own Gaussian prior N(0, 1/alpha_j). Alternating
      (1) Laplace approximation of the posterior over w (weighted IRLS / Newton), and
      (2) evidence updates alpha_j = gamma_j / mu_j^2 with gamma_j = 1 - alpha_j Sigma_jj
    drives most alpha_j to infinity; those basis functions are pruned and the survivors are
    the "relevance vectors". No C to tune: the prior's strength is learned from the data.
    Candidate basis centres: n_centres training points (half positives, half negatives),
    since the full N x N kernel (~40k^2) is too large."""
    def __init__(self, n_centres=200, seed=0, outer=60, prune=1e6):
        self.M, self.seed, self.outer, self.prune = n_centres, seed, outer, prune

    def _phi(self, Z):
        return np.c_[np.ones(len(Z)), rbf_kernel(Z, self.centres, gamma=self.gamma)]

    def fit(self, Xtr, ytr, wtr, Xva=None, yva=None):
        rng = np.random.default_rng(self.seed)
        self.sc = StandardScaler().fit(Xtr)
        Z = self.sc.transform(Xtr)
        self.gamma = 1.0 / Z.shape[1]
        pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
        k = min(self.M // 2, len(pos))
        sel = np.r_[rng.choice(pos, k, replace=False), rng.choice(neg, self.M - k, replace=False)]
        self.centres = Z[sel]
        Phi = self._phi(Z)
        y = ytr.astype(float)
        s = wtr.astype(float)
        active = np.arange(Phi.shape[1])
        alpha = np.ones(Phi.shape[1])
        mu = np.zeros(Phi.shape[1])
        for _ in range(self.outer):
            P = Phi[:, active]
            A = alpha[active]
            m = mu[active]
            for _ in range(25):                          # Newton on the weighted log posterior
                p = 1 / (1 + np.exp(-np.clip(P @ m, -30, 30)))
                g = P.T @ (s * (y - p)) - A * m
                H = (P * (s * p * (1 - p))[:, None]).T @ P + np.diag(A)
                step = np.linalg.solve(H, g)
                m = m + step
                if np.abs(step).max() < 1e-6:
                    break
            Sigma = np.linalg.inv(H)
            gam = 1 - A * np.diag(Sigma)
            A_new = np.clip(gam, 1e-12, None) / np.maximum(m ** 2, 1e-12)
            mu[:] = 0
            mu[active] = m
            alpha[active] = A_new
            keep = alpha[active] < self.prune
            keep[0] = True                               # always keep the bias
            if np.allclose(A_new[keep], A[keep], rtol=1e-3) and keep.all():
                break
            active = active[keep]
        self.active, self.w = active, mu[active]
        self.n_relevance = len(active) - 1
        return self

    def score(self, X):
        return self._phi(self.sc.transform(X))[:, self.active] @ self.w


class Stump:
    """Threshold baseline: score = sign * one input dimension. The dimension and sign with the best
    weighted training AUPRC are picked; the decision threshold is then chosen on validation like
    every other model. No fitting beyond that choice."""
    def fit(self, Xtr, ytr, wtr, Xva=None, yva=None):
        best = -1
        for j in range(Xtr.shape[1]):
            for sgn in (1, -1):
                a = average_precision_score(ytr, sgn * Xtr[:, j], sample_weight=wtr)
                if a > best:
                    best, self.j, self.sgn = a, j, sgn
        self.C = self.sgn * (self.j + 1)        # logged: +/- (1-based) chosen dimension
        return self

    def score(self, X):
        return self.sgn * X[:, self.j]


class Mahalanobis:
    """Outlier baseline, uses no labels: score = squared Mahalanobis distance of the input from the
    training data's mean (Ledoit-Wolf covariance). 'Is this second unusual for a pupil?'"""
    def fit(self, Xtr, ytr=None, wtr=None, Xva=None, yva=None):
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf().fit(Xtr)
        self.mu, self.P = lw.location_, lw.precision_
        return self

    def score(self, X):
        Z = X - self.mu
        return np.einsum("ij,jk,ik->i", Z, self.P, Z)


def make(kind, seed=0, quick=False):
    if kind in ("stump", "zlevel"):
        return Stump()
    if kind == "mahal":
        return Mahalanobis()
    if kind in ("logreg", "svm_linear", "svm_rbf"):
        return WLinear(kind, seed=seed)
    if kind == "mlp":
        return WMLP(seed=seed, max_epochs=40 if quick else 400)
    if kind == "mlp_v2":                         # lr 1e-3, validation checked every epoch, 5 seeds averaged
        return WMLPEnsemble(lr=1e-3, eval_every=1, max_epochs=60 if quick else 400)
    if kind == "rvm":
        return RVM(seed=seed, outer=15 if quick else 60)
    raise ValueError(kind)
