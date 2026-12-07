"""Pupil round 2: extra inputs, models and config suites for experiments/nested.py (same protocol, new output dir).

    python -m experiments.nested --suite mlp --out results/nested_pupil2 --worker 0 --nworkers 2
    python -m experiments.pupil2 frontier results/nested_pupil2       # compare to the round-1 validation frontier

Inputs ("kind"; the window T - p_a .. T + p_r comes from the config unless a part overrides it with "@aXrY"):
    zl_b{B}_g{G}[_max|_min]  one number: mean (or max / min of the per-second means) of the pupil over the window,
                             minus the mean of the B s of history that end G s before the window, / that history's SD.
                             zl_b30_g0 is the round-1 "zlevel" input.
    zwin{H}_b{B}             the window resampled to H Hz, each sample z-scored against the B s of history before the
                             window (per-viewer adaptive baseline): H * n dims. A linear model on it is a matched filter.
    dzwin{H}_b{B}            first differences of zwin{H}_b{B} (the derivative of the baseline-relative trace)
    feat3, raw20, clock      as round 1;  "clock+<kind>" prepends the clock;  "<k1>&<k2>" concatenates parts.
    "...group..."            (not used unless named) the 15-viewer average: a DIFFERENT task, labelled as such.
Models (beyond round 1's): mlp2 (fixed MLP, see nested.py), meandiff (template = weighted class-mean difference,
score = dot product: the matched filter learned on training folds), lda (same with a Ledoit-Wolf-whitened template),
ens:<m1>/<d1>,<m2>/<d2> (members on consecutive column blocks of widths d1, d2; their scores become training-set
percentiles and are mixed with weight alpha on member 1, alpha chosen in the inner loop).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

from . import data as D
from . import wmodels as WM
from .run_windows import make_input as make_input_base

HZ = D.HZ
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


# ------------------------------------------------------------------ inputs
def _cum(x):
    return np.r_[0.0, np.cumsum(x, dtype=np.float64)]


def _history(x, a, base_s, gap):
    """Mean and SD of the base_s s of samples ending gap s before second a (per anchor), and #samples."""
    c1, c2 = _cum(x), _cum(x * x)
    be = np.maximum(0, a - gap) * HZ
    bs = np.maximum(0, a - gap - base_s) * HZ
    n = be - bs
    nn_ = np.maximum(n, 1)
    mu = (c1[be] - c1[bs]) / nn_
    sd = np.sqrt(np.maximum((c2[be] - c2[bs]) / nn_ - mu ** 2, 0))
    return mu, sd, n


def zl_input(seq, p_a, p_r, base_s=30, gap=0, stat="mean"):
    x = seq.x20.astype(np.float64)
    Tn = len(x) // HZ
    sec = x.reshape(Tn, HZ).mean(1)
    t = np.arange(Tn)
    a, b = np.maximum(0, t - p_a), np.minimum(Tn, t + p_r + 1)
    mu, sd, n = _history(x, a, base_s, gap)
    if stat == "mean":
        c = _cum(x)
        v = (c[b * HZ] - c[a * HZ]) / ((b - a) * HZ)
    else:
        idx = np.clip(t[:, None] + np.arange(-p_a, p_r + 1)[None, :], 0, Tn - 1)
        v = getattr(sec[idx], stat)(1)
    z = (v - mu) / (sd + 1e-6)
    z[n < min(5, base_s) * HZ] = 0                       # too little history: no evidence
    return z[:, None].astype(np.float32)


def zwin_input(seq, p_a, p_r, hz=4, base_s=30, diff=False):
    x = seq.x20.astype(np.float64)
    Tn = len(x) // HZ
    q = x.reshape(Tn, hz, HZ // hz).mean(2)              # (T, hz)
    t = np.arange(Tn)
    idx = np.clip(t[:, None] + np.arange(-p_a, p_r + 1)[None, :], 0, Tn - 1)
    Wn = q[idx].reshape(Tn, -1)
    mu, sd, n = _history(x, np.maximum(0, t - p_a), base_s, 0)
    Z = (Wn - mu[:, None]) / (sd[:, None] + 1e-6)
    Z[n < min(5, base_s) * HZ] = 0
    if diff:
        Z = np.diff(Z, axis=1) * hz
    return Z.astype(np.float32)


_STIM = {}


def stim_input(game, p_a, p_r):
    """Stimulus only (no brain data): luminance, motion and their absolute changes (experiments/fmri_data.py
    stimulus_inputs) for seconds T - p_a .. T + p_r, edge-padded: 4 n dims. Same for every viewer."""
    if not _STIM:
        from . import fmri_data as F
        cov = F.covariates()
        _STIM.update({g: F.stimulus_inputs(g, cov) for g in D.GAMES})
    x = _STIM[game]
    Tn = len(x)
    idx = np.clip(np.arange(Tn)[:, None] + np.arange(-p_a, p_r + 1)[None, :], 0, Tn - 1)
    return x[idx].reshape(Tn, -1).astype(np.float32)


_LR = {}


def lum_resid(seq, lags=5):
    """The viewer's pupil with LAGGED stimulus regressed out: luminance and |change in luminance| at lags 0..lags s
    (20 Hz, stimulus held within each second), OLS per (viewer, game) over the clip. Uses only the video, never the
    labels; like the provided preprocessing (which removed luminance at lag 0 only) the betas use the whole clip."""
    key = (seq.game, seq.subject)
    if key not in _LR:
        st = stim_input(seq.game, 0, 0)                      # (T, 4): lum, |dlum|, motion, |dmotion|
        cols = []
        for j in (0, 1):
            v = np.repeat(st[:, j], HZ)
            for k in range(0, lags * HZ + 1, HZ // 2):
                cols.append(np.r_[np.full(k, v[0]), v[:len(v) - k]])
        Z = np.column_stack(cols + [np.ones(len(seq.x20))])
        x = seq.x20.astype(np.float64)
        beta, *_ = np.linalg.lstsq(Z, x, rcond=None)
        _LR[key] = (x - Z @ beta).astype(np.float32)
    return D.Seq(seq.game, seq.subject, _LR[key])


def _lag_design(game, lags=5):
    st = stim_input(game, 0, 0)
    cols = []
    for j in (0, 1):
        v = np.repeat(st[:, j], HZ)
        for k in range(0, lags * HZ + 1, HZ // 2):
            cols.append(np.r_[np.full(k, v[0]), v[:len(v) - k]])
    Z = np.column_stack(cols)
    return Z - Z.mean(0)


_LRO, _ALLX = {}, {}


def lum_resid_other(seq, lags=5):
    """Lag-aware light-reflex correction fitted WITHOUT this game: per viewer, one set of betas for luminance and
    |change in luminance| at lags 0..lags s (0.5 s steps), fitted on the viewer's OTHER 8 games (each game demeaned),
    applied to this game. Removes the viewer's generic light response only, never this game's own collinear variance."""
    key = (seq.game, seq.subject)
    if key not in _LRO:
        if not _ALLX:
            _ALLX.update({(s.game, s.subject): s.x20.astype(np.float64) for s in D.load_sequences("individual")})
        others = [g for g in D.GAMES if g != seq.game and (g, seq.subject) in _ALLX]
        Z = np.concatenate([_lag_design(g, lags) for g in others])
        x = np.concatenate([_ALLX[g, seq.subject] - _ALLX[g, seq.subject].mean() for g in others])
        beta, *_ = np.linalg.lstsq(Z, x, rcond=None)
        xg = seq.x20.astype(np.float64)
        _LRO[key] = (xg - xg.mean() - _lag_design(seq.game, lags) @ beta).astype(np.float32)
    return D.Seq(seq.game, seq.subject, _LRO[key])


_NOLUM, NOLUM_B1 = {}, {}


def lum20_interp(game):
    """Luminance at 20 Hz exactly as process_pupil.regress_out_luminance built it (1 Hz, linearly interpolated);
    z-scored within game (same column span once an intercept is included)."""
    from . import fmri_data as F
    if "cov" not in _NOLUM:
        _NOLUM["cov"] = F.covariates()
    lum = _NOLUM["cov"][game].luminance.to_numpy(float)
    n = D.T[game] * HZ
    return np.interp(np.arange(n) / HZ, np.arange(len(lum)), lum)


def no_lum(seq, lags=5):
    """APPROXIMATE deployment-faithful pupil: undo process_pupil.py's same-instant luminance regression.
    The provided trace is r = x - b0 - b1 * lum20 (one OLS per viewer x game). Regressing r on [1, lum20 at lags
    0, 0.5, ..., lags s] gives coefficients beta_x - b1 * e_0 exactly (OLS is linear and lum20 is a column), so
    b1 = beta_x,0 - c0. Assuming the raw pupil has no INSTANTANEOUS luminance response beyond what lags >= 0.5 s
    explain (beta_x,0 = 0; the light reflex has ~0.2-0.5 s latency and peaks ~1 s), b1 ~ -c0 and
    x ~ r + b1 * lum20 (+ a per-game constant, irrelevant to every input here, which are all baseline-relative).
    The raw / blink-cleaned traces (data/cleaned, process_pupil.NONFMRI_DIR) are not on this machine."""
    if D.PUPIL_RAW:                                          # raw arrays (2026-12-06): nothing to undo
        return seq
    key = (seq.game, seq.subject)
    if key not in _NOLUM:
        L = lum20_interp(seq.game)
        cols = [np.r_[np.full(k, L[0]), L[:len(L) - k]] for k in range(0, lags * HZ + 1, HZ // 2)]
        Z = np.column_stack([np.ones(len(L))] + cols)
        r = seq.x20.astype(np.float64)
        c, *_ = np.linalg.lstsq(Z, r, rcond=None)
        b1 = -c[1]
        NOLUM_B1[key] = b1
        _NOLUM[key] = (r + b1 * L).astype(np.float32)
    return D.Seq(seq.game, seq.subject, _NOLUM[key])


def _part(seq, kind, p_a, p_r):
    m = re.fullmatch(r"(.+)@a(\d+)r(\d+)", kind)
    if m:
        kind, p_a, p_r = m.group(1), int(m.group(2)), int(m.group(3))
    if kind.endswith("_nolum"):                              # raw pupil: exact with the raw arrays (D.PUPIL_RAW),
        return _part(seq if D.PUPIL_RAW else no_lum(seq), kind[:-6], p_a, p_r)   # else approximately undone
    if kind.endswith("_lro"):                                # light reflex fitted on the viewer's other games
        return _part(lum_resid_other(seq), kind[:-4], p_a, p_r)
    if kind.endswith("_lr"):                                 # pupil with lagged luminance regressed out
        return _part(lum_resid(seq), kind[:-3], p_a, p_r)
    if kind == "stim":
        return stim_input(seq.game, p_a, p_r)
    if kind.startswith("clock+"):
        return np.concatenate([D.rep_time(seq), _part(seq, kind[6:], p_a, p_r)], 1)
    m = re.fullmatch(r"zl_b(\d+)_g(\d+)(?:_(max|min))?", kind)
    if m:
        return zl_input(seq, p_a, p_r, int(m.group(1)), int(m.group(2)), m.group(3) or "mean")
    m = re.fullmatch(r"(d?)zwin(\d+)_b(\d+)", kind)
    if m:
        return zwin_input(seq, p_a, p_r, hz=int(m.group(2)), base_s=int(m.group(3)), diff=bool(m.group(1)))
    return make_input_base(seq, dict(kind=kind, p_a=p_a, p_r=p_r))


def make_input(seq, c):
    kind = c["kind"].replace("group:", "")
    if "&" not in kind and "@" not in kind and kind == c["kind"]:
        try:
            return make_input_base(seq, c)                   # round-1 kinds: exactly as before
        except ValueError:
            pass
    return np.concatenate([_part(seq, k, c["p_a"], c["p_r"]) for k in kind.split("&")], 1).astype(np.float32)


# ------------------------------------------------------------------ models
class MeanDiff:
    """Matched filter: template = weighted mean of positive rows - weighted mean of negative rows."""
    def __init__(self, whiten=False):
        self.whiten = whiten

    def fit(self, Xtr, ytr, wtr, Xva=None, yva=None):
        p = ytr == 1
        mp = np.average(Xtr[p], 0, wtr[p])
        mn = np.average(Xtr[~p], 0, wtr[~p])
        self.w = mp - mn
        if self.whiten:
            R = np.concatenate([Xtr[p] - mp, Xtr[~p] - mn])
            self.w = np.linalg.solve(LedoitWolf().fit(R).covariance_, self.w)
        return self

    def score(self, X):
        return X @ self.w


def _pct(ref, s):
    return np.searchsorted(ref, s, "right") / len(ref)


class Ens:
    """Members on column blocks; scores -> training percentiles; alpha * member1 + (1 - alpha) * member2."""
    def __init__(self, spec, alpha):
        self.spec, self.alpha = spec, alpha

    def fit(self, Xtr, ytr, wtr, Xva=None, yva=None):
        self.ms, self.refs, o = [], [], 0
        for name, d in self.spec:
            d = d or Xtr.shape[1] - o                        # width 0 = the remaining columns
            Z = Xtr[:, o:o + d]
            m = (WM.WLinear(name, C_grid=(0.001,)) if name in ("logreg", "svm_rbf", "svm_linear")
                 else build(name, None)).fit(Z, ytr, wtr, Z[:50], ytr[:50])
            self.ms.append((m, o, d))
            self.refs.append(np.sort(m.score(Z)))
            o += d
        return self

    def score(self, X):
        ps = [_pct(r, m.score(X[:, o:o + d])) for (m, o, d), r in zip(self.ms, self.refs)]
        return self.alpha * ps[0] + (1 - self.alpha) * ps[1]


MODELS = {"meandiff", "lda"}


def hp_space(model):
    if model.startswith("ens:"):
        return "alpha", list(ALPHAS)
    return None, [None]


def build(model, hp):
    if model == "meandiff":
        return MeanDiff()
    if model == "lda":
        return MeanDiff(whiten=True)
    if model.startswith("ens:"):
        spec = [(m.split("/")[0], int(m.split("/")[1])) for m in model[4:].split(",")]
        return Ens(spec, hp)
    return WM.make({"zlevel": "stump"}.get(model, model))


class _Models(set):
    def __contains__(self, m):
        return set.__contains__(self, m) or str(m).startswith("ens:")


MODELS = _Models(MODELS)


# ------------------------------------------------------------------ configs
def cfg(model, kind, p_a, p_r, tag="", **kw):
    side = "left" if p_r == 0 else "both"
    nm = model.split(":")[0] if model.startswith("ens:") else model
    return dict(name=f"{nm}_{kind}_a{p_a}r{p_r}_gauss3{tag}", model=model, kind=kind, p_a=p_a, p_r=p_r,
                target="gauss3", side=side, seed=0, **kw)


MLP_OPTS = dict(shapes=[(5, 3), (16,), (16, 8), (32, 16)], wds=[1e-3], lr=1e-2, min_epochs=20, max_epochs=150)


def configs(suite):
    out = []
    if suite == "mlp":
        for kind, ws in (("feat3", [(0, 0), (2, 0), (4, 0), (2, 2), (2, 4)]), ("raw20", [(0, 0), (2, 0), (2, 2)])):
            for p_a, p_r in ws:
                out.append(cfg("mlp2", kind, p_a, p_r, mlp=MLP_OPTS))
        return out
    from . import pupil2_suites
    return pupil2_suites.SUITES[suite]()


# ------------------------------------------------------------------ frontier
def load_curves(d):
    d = Path(d)
    return {p.stem: json.loads(p.read_text()) for p in sorted((d / "curves").glob("*.json"))}


def random_curves():
    from . import nested as N
    rng = np.random.default_rng(0)
    seqs = D.load_sequences("individual")
    preds = [(s.game, rng.uniform(size=D.T[s.game])) for s in seqs]
    return {w: N.curves(preds, win) for w, win in N.WINS.items()}


def _pts(cv):
    return [(r, p) for r, p in zip(cv["recall"], cv["precision"]) if r is not None and p is not None and r > 0]


def envelope(curve_list):
    """Upper envelope: f(r) = max precision among points with recall >= r."""
    pts = sorted(set(p for cv in curve_list for p in _pts(cv)))
    rs = np.array([r for r, _ in pts])
    ps = np.array([p for _, p in pts])
    best = np.maximum.accumulate(ps[::-1])[::-1] if len(ps) else ps
    return lambda r: float(best[np.searchsorted(rs, r - 1e-12)]) if len(rs) and r <= rs[-1] + 1e-12 else 0.0


def owners(curves, win, split, names):
    """For each recall point of the envelope, which config owns it (validation)."""
    pts = [(r, p, n) for n in names for r, p in _pts(curves[n][win][split])]
    pts.sort(key=lambda x: (-x[0], -x[1]))
    out, best = [], -1
    for r, p, n in pts:
        if p > best:
            out.append((r, p, n))
            best = p
    return out[::-1]


def beats(new, old_curves, win, names):
    """Points of `new` above the envelope of `names` (validation), with the test check at the same alert rates:
    test precision of `new` vs the test envelope of the configs that own the validation envelope there."""
    env_v = envelope([old_curves[n][win]["val"] for n in names])
    own = owners(old_curves, win, "val", names)
    res = []
    nv, nt = new[win]["val"], new[win]["test"]
    for i, (r, p) in enumerate(zip(nv["recall"], nv["precision"])):
        if r is None or p is None or r == 0:
            continue
        m = p - env_v(r)
        if m > 0:
            ow = sorted({n for rr, pp, n in own if rr >= r - 1e-12}, key=lambda n: 0)[:3]
            ow_names = [n for rr, pp, n in own if rr >= r - 1e-12][:1]
            env_t = envelope([old_curves[n][win]["test"] for n in ow_names]) if ow_names else (lambda r: 0.0)
            rt, pt = nt["recall"][i], nt["precision"][i]
            res.append(dict(alert=i, val_recall=r, val_prec=p, val_margin=round(m, 4), owner=ow_names[0] if ow_names else None,
                            test_recall=rt, test_prec=pt,
                            test_margin=None if pt is None or rt is None or rt == 0 else round(pt - env_t(rt), 4)))
    return res


def p_r_of(name):
    return int(re.search(r"_a(\d+)r(\d+)_gauss3", name).group(2))


def stim_curves():
    """Round-1 stimulus-only models (experiments/fmri_nested.py, one stream per game)."""
    out = {k: v for k, v in load_curves(D.REPO / "results/fmri_nested").items() if "_stim_" in k}
    # round-2 no-pupil stimulus baselines (stimulus alone, clock + stimulus; replicated per viewer)
    out.update({k: v for k, v in load_curves(D.REPO / "results/nested_pupil2").items()
                if re.fullmatch(r"logreg_(clock\+)?stim_a\d+r\d+_gauss3", k)})
    return out


def frontier_report(new_dir, old_dir="results/nested", min_recall=0.0, ref="pupil", new_filter=None):
    """ref: 'pupil' (round-1 pupil configs) or 'stim' (round-1 pupil configs + stimulus-only configs)."""
    from . import nested as N
    old = load_curves(D.REPO / old_dir)
    if ref == "stim":
        old.update(stim_curves())
    new = load_curves(D.REPO / new_dir)
    if new_filter:
        new = {k: v for k, v in new.items() if new_filter(k)}
    rows = {}
    import pandas as pd
    fs = sorted((D.REPO / new_dir).glob("rows_*.csv"))
    meta = pd.concat([pd.read_csv(f) for f in fs]).set_index("name") if fs else None
    for clock in (True, False):
        for win in N.WINS:
            # anticipation: pre-event (causal / tunnel, p_r = 0) models only, old and new
            ok = (lambda n: True) if win == "det" else (lambda n: p_r_of(n) == 0)
            names = [n for n in old if (clock or "clock" not in n) and ok(n)]
            for nm, cv in new.items():
                if (not clock and "clock" in nm) or not ok(nm) or (ref == "stim" and nm in old):
                    continue
                b = [x for x in beats(cv, old, win, names) if x["val_recall"] >= min_recall]
                if b:
                    rows[(nm, win, clock)] = b
    return rows


def summarize(new_dir, file=sys.stdout, ref="pupil"):
    rep = frontier_report(new_dir, ref=ref)
    for (nm, win, clock), b in sorted(rep.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        rr = [x["val_recall"] for x in b]
        tm = [x["test_margin"] for x in b if x["test_margin"] is not None]
        print(f"{win} {'with-clock-frontier' if clock else 'no-clock':<20} {nm:<55} n={len(b):2d} "
              f"recall {min(rr):.3f}-{max(rr):.3f} max val margin {max(x['val_margin'] for x in b):+.3f} "
              f"test margin median {np.median(tm) if tm else float('nan'):+.3f} (+ in {sum(t > 0 for t in tm)}/{len(tm)})",
              file=file)


if __name__ == "__main__":
    if sys.argv[1] == "frontier":
        summarize(sys.argv[2], ref=sys.argv[3] if len(sys.argv) > 3 else "pupil")


# ------------------------------------------------------------------ paired comparisons (test predictions)
def load_preds(name, d="results/nested_pupil2"):
    z = np.load(D.REPO / d / "preds" / f"{name}_seed0.npz")
    return {(int(g), str(s)): z[f"score_{i}"] for i, (g, s) in enumerate(zip(z["games"], z["subjects"]))}


def paired_report(pairs, d="results/nested_pupil2", n_boot=1000, file=sys.stdout):
    """Per-second test AUPRC(A) - AUPRC(B) on the same viewer-seconds (30 s block bootstrap, experiments/paired.py)."""
    from . import nested as N
    from .paired import paired
    import pandas as pd
    rows = pd.concat([pd.read_csv(f) for f in sorted((D.REPO / d).glob("rows_*.csv"))]).set_index("name")
    out = []
    for A, B in pairs:
        a, b = load_preds(A, d), load_preds(B, d)
        for k, win in N.WINS.items():
            diff, lo, hi, p = paired(a, b, win, n_boot=n_boot)
            r = dict(A=A, B=B, win=k, d_auprc=diff, lo=lo, hi=hi, p_le0=p,
                     ev_ap_val_A=rows.loc[A, f"{k}_event_ap_val"], ev_ap_val_B=rows.loc[B, f"{k}_event_ap_val"],
                     ev_ap_test_A=rows.loc[A, f"{k}_event_ap"], ev_ap_test_B=rows.loc[B, f"{k}_event_ap"])
            out.append(r)
            print(f"{k} {A:<44} - {B:<30} sec-AUPRC {diff:+.3f} ({lo:+.3f},{hi:+.3f}) P<=0 {p:.3f} | event AP val "
                  f"{r['ev_ap_val_A']:.3f} vs {r['ev_ap_val_B']:.3f}, test {r['ev_ap_test_A']:.3f} vs {r['ev_ap_test_B']:.3f}",
                  file=file, flush=True)
    return out


def table(new_dir="results/nested_pupil2"):
    import pandas as pd
    fs = sorted((D.REPO / new_dir).glob("rows_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    cols = ["name", "det_event_ap_val", "det_event_ap", "ant_event_ap_val", "ant_event_ap", "det_auprc", "hp_chosen"]
    return d[cols]


def beat_summary(new_dir="results/nested_pupil2", refs=("pupil", "stim"), min_pts=3):
    """One line per (config, scoring window, reference frontier, clock or not) where the config's validation curve is
    above the reference validation frontier at >= min_pts alert rates."""
    out = []
    for ref in refs:
        rep = frontier_report(new_dir, ref=ref)
        for (nm, win, clock), b in rep.items():
            if len(b) < min_pts:
                continue
            tm = [x["test_margin"] for x in b if x["test_margin"] is not None]
            out.append(dict(name=nm, win=win, ref=ref, frontier="all (incl. clock)" if clock else "no clock",
                            n_pts=len(b), rec_lo=min(x["val_recall"] for x in b), rec_hi=max(x["val_recall"] for x in b),
                            max_val_margin=max(x["val_margin"] for x in b),
                            mean_val_margin=float(np.mean([x["val_margin"] for x in b])),
                            test_margin_median=float(np.median(tm)) if tm else np.nan,
                            test_pos=f"{sum(t > 0 for t in tm)}/{len(tm)}"))
    import pandas as pd
    return pd.DataFrame(out)


def event_ap_boot(A, B, dA="results/nested_pupil2", dB="results/nested_pupil2", n_boot=200, seed=0):
    """Paired game-level bootstrap of the per-event test AP difference A - B (9 games resampled with replacement;
    coarse: only 7 games have events). Returns {win: (diff, lo, hi, P(diff <= 0))}."""
    from . import nested as N
    a, b = load_preds(A, dA), load_preds(B, dB)
    keys = sorted(set(a) & set(b))
    rng = np.random.default_rng(seed)
    out = {}
    for k, win in N.WINS.items():
        def ap(sel, P_):
            return N.event_ap(N.curves([(g, -P_[g, s]) for gg in sel for (g, s) in keys if g == gg], win))
        d0 = ap(D.GAMES, a) - ap(D.GAMES, b)
        bs = []
        for _ in range(n_boot):
            sel = list(rng.choice(D.GAMES, len(D.GAMES)))
            if not any(D.N_EVENTS[g] for g in sel):
                continue
            bs.append(ap(sel, a) - ap(sel, b))
        bs = np.array(bs)
        out[k] = (d0, *np.percentile(bs, [2.5, 97.5]), float((bs <= 0).mean()))
    return out
