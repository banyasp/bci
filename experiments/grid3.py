"""Grid 3 (2026-12-06 pm design): nested selection of every model family under the aligned targets, per-second scoring
on two test sets.

    python -m experiments.grid3 PHASE        # PHASE in grid3_plan.PHASES -> results/grid3/<target>/<config>.json, preds/

DESIGN (all choices on validation, test only measures)
  Training target ("target"): aligned_run.aligned_targets(events, weights): y(tau) = 1 if t - 2 <= tau <= t + 5 for a
    training event t, else 0; sample weight Gaussian exp(-(tau - t)^2 / (2 * 1.5^2)) or flat 1 inside, 1 outside;
    classes rebalanced (windowed.balance). events: "main" (40 big swings) or "all" (260 plays).
  Test sets ("eval"): "main" (40 big swings) and "all" (260 plays). Per-second rule (rule_perseconds): recall over
    events (>= 1 flagged second in [t-2, t+5]), precision over flagged seconds (inside any window). Event AP.
  Cross-validation: leave-one-game-out outer loop; inner loop = nested.inner_pairs (4 validation pairs of the 8
    training games; train on 6, validate on 2). Each viewer x game is one stream; models pool the 14 viewers.
  Models: one classifier per input block ("member"; architecture logreg | svm_lin | svm_rbf | mlp, see ARCH and
    fit_member), inputs standardized on the training seconds, balanced sample weights in every fit. Member output -> its percentile among its own training scores.
    Families: pupil only (pupil member), fMRI only (fMRI member), late fusion: alpha * pct_pupil + (1 - alpha) * pct_fMRI.
    Any score -> alert rate via the training seconds (nested.rate_fn), so thresholds mean "flag the top x% of seconds".
  Hyperparameters, chosen per outer fold on validation for EACH eval set separately (selection metric = per-second
    event AP on that eval set, mean over the 4 pairs), 1-SE rule (nested.select_hp; simplest = smallest C, smallest
    K / k): pupil (C_p), fMRI (member hp K or k, C_f), then alpha given those (order 0.5, 0.25, 0.75, 0, 1).
    "1se" = per-fold choices (nested estimate); "locked" = the modal setting refit in every fold (one model spec).
  Input windows (p_a, p_r) are separate configs (compared on validation in the summary).
Outputs per (target, config): rows for every family x eval x rule (test AP, val AP, precision at 50% recall, false
positives / min, per-fold choices, stability), mean validation AP of every candidate (sensitivity), and test + val
alert-rate predictions for the 1se and locked models.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "6")

import json
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import aligned_run as AR
from . import data as D
from . import fmri_data as F
from . import fusion as FU
from . import nested as N
from . import pupil2 as P2
from . import tgt_common as TC
from . import windowed as W
from .rep_core import atlas, window
from .rep_reps import CorrCA

OUT = D.REPO / "results" / "grid3"
SUBJ = list(F.SUBJECTS)
ALPHAS = (0.5, 0.25, 0.75, 0.0, 1.0)
RULES = ("1se", "best")   # nested.select_hp: simplest within 1 SE of the best mean, or the best mean
EVAL = {"main": TC.event_times("main"), "all": TC.event_times("all")}
WIN = (2, 5)


# ------------------------------------------------------------------ members (input blocks)
class Pupil:
    """22 dims for p_a = 2, p_r = 4: pupil level at tau vs the previous 30 s, + [peak, slope, area] of each 1 s chunk at
    tau - p_a .. tau + p_r (raw pupil, Dylan's 2026-12-06 arrays)."""
    def __init__(self, pa=2, pr=4):
        self.pa, self.pr, self.hps, self.name, self._c = pa, pr, [None], f"pupil_a{pa}r{pr}", {}

    def fit(self, games, tg):
        return None

    def features(self, st, hp, g):
        if g not in self._c:
            ps = FU.pupil_seqs()
            kind = f"zl_b30_g0_nolum@a0r0&feat3_nolum@a{self.pa}r{self.pr}"
            self._c[g] = np.stack([P2.make_input(ps[g, str(int(s))], dict(kind=kind, p_a=self.pa, p_r=self.pr)) for s in SUBJ])
        return self._c[g]


class Atlas:
    """Region time series, seconds tau - p_a .. tau + p_r (R regions x (p_a + 1 + p_r) seconds)."""
    def __init__(self, at, pa=0, pr=6):
        self.at, self.pa, self.pr, self.hps, self.name, self._c = at, pa, pr, [None], f"{at}_a{pa}r{pr}", {}

    def fit(self, games, tg):
        return None

    def features(self, st, hp, g):
        if g not in self._c:
            self._c[g] = window(atlas(self.at)[g], self.pa, self.pr)
        return self._c[g]


class Corr:
    """Voxel correlated components (CorrCA, 12 mm grey-matter cubes) fitted on the training games (label-free); top K."""
    def __init__(self, Ks=(1, 2, 3, 5), pa=0, pr=6):
        self.r = CorrCA("gm12", Ks=Ks, p_a=pa, p_r=pr)
        self.hps, self.name = list(Ks), f"corrca_gm12_K{'-'.join(map(str, Ks))}_a{pa}r{pr}"

    def fit(self, games, tg):
        return self.r.fit(games)

    def features(self, st, K, g):
        return self.r.features(st, K, g)


class TopK:
    """Lightweight: only the k regions most associated with the TRAINING target (chosen inside each training set):
    score_r = max over the window's seconds of |weighted correlation(region r at tau + l, y(tau))|; then all their
    seconds tau - p_a .. tau + p_r as input. Fewer measurement sites."""
    def __init__(self, at, ks=(3, 5, 10, 20), pa=0, pr=6):
        self.at, self.pa, self.pr, self.hps, self.name = at, pa, pr, list(ks), f"top_{at}_k{'-'.join(map(str, ks))}_a{pa}r{pr}"

    def fit(self, games, tg):
        X = atlas(self.at)
        y = np.concatenate([np.tile(tg[g][0], X[g].shape[0]) for g in games]).astype(float)
        w = W.balance(y, np.concatenate([np.tile(tg[g][1], X[g].shape[0]) for g in games]))
        best = None
        for l in range(-self.pa, self.pr + 1):
            Z = np.concatenate([window(X[g], -l, l)[..., -X[g].shape[2]:].reshape(-1, X[g].shape[2]) if l >= 0 else
                                window(X[g], -l, 0)[..., :X[g].shape[2]].reshape(-1, X[g].shape[2]) for g in games])
            mz, my = np.average(Z, 0, w), np.average(y, weights=w)
            cov = np.average((Z - mz) * (y - my)[:, None], 0, w)
            r = np.abs(cov / np.sqrt(np.average((Z - mz) ** 2, 0, w) * np.average((y - my) ** 2, weights=w) + 1e-12))
            best = r if best is None else np.maximum(best, r)
        return np.argsort(best)[::-1]

    def features(self, order, k, g):
        return window(atlas(self.at)[g][:, :, order[:k]], self.pa, self.pr)


class Clock:
    """Time-only competitor: [t, t / T] (identical for every viewer). Not a brain model."""
    hps, name = [None], "clock_t_tT"

    def fit(self, games, tg):
        return None

    def features(self, st, hp, g):
        t = np.arange(D.T[g], dtype=np.float32)
        return np.repeat(np.c_[t, t / D.T[g]][None], len(SUBJ), 0)


# ------------------------------------------------------------------ fitting and scoring
ARCH = {   # architecture -> (hyperparameter name, grid SIMPLEST FIRST for the 1-SE rule) per member slot
    "logreg": ("C", {"p": (1e-6, 1e-5, 1e-4, 1e-3, 1e-2), "f": (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)}),
    "svm_lin": ("C", {"p": (1e-5, 1e-4, 1e-3, 1e-2), "f": (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)}),
    "svm_rbf": ("C", {"p": (1e-3, 1e-2, 1e-1, 1.0), "f": (1e-3, 1e-2, 1e-1, 1.0)}),
    "mlp": ("weight_decay", {"p": (1e-1, 1e-2, 1e-3), "f": (1e-1, 1e-2, 1e-3)}),
}


def fit_member(m, st, hp, grid, arch, tr, evs, tg):
    """{h: (pct on the training seconds, {g: (14, T) pct on game g})} for one member setting, for each h in grid.
    logreg: L2 logistic regression (lbfgs, warm-started along the C grid). svm_lin: linear SVM (squared hinge,
    LinearSVC). svm_rbf: RBF-kernel SVM approximated by 300 Nystroem features (gamma = 1 / D) + linear SVM.
    mlp: D -> 16 -> 1 ReLU network, weighted BCE, Adam (lr 0.01), 30 epochs, weight decay = h, seed 0.
    Inputs standardized on the training seconds; every fit uses the balanced sample weights."""
    from sklearn.kernel_approximation import Nystroem
    from sklearn.svm import LinearSVC
    from . import wmodels as WM
    f0 = m.features(st, hp, tr[0])
    d = f0.shape[-1]
    Xtr = np.concatenate([m.features(st, hp, g).reshape(-1, d) for g in tr])
    y = np.concatenate([np.tile(tg[g][0], len(SUBJ)) for g in tr])
    wb = W.balance(y, np.concatenate([np.tile(tg[g][1], len(SUBJ)) for g in tr]))
    sc = StandardScaler().fit(Xtr)
    Z = sc.transform(Xtr)
    Ze = {g: sc.transform(m.features(st, hp, g).reshape(-1, d)) for g in evs}
    if arch == "svm_rbf":
        ny = Nystroem(gamma=1.0 / d, n_components=300, random_state=0).fit(Z)
        Z, Ze = ny.transform(Z), {g: ny.transform(z) for g, z in Ze.items()}
    out = {}
    clf = LogisticRegression(C=grid[0], max_iter=3000, warm_start=True) if arch == "logreg" else None
    for h in (sorted(grid) if arch == "logreg" else grid):
        if arch == "logreg":
            clf.set_params(C=h)
            clf.fit(Z, y, sample_weight=wb)
            sfun = clf.decision_function
        elif arch in ("svm_lin", "svm_rbf"):
            c2 = LinearSVC(C=h, dual=False, max_iter=5000).fit(Z, y, sample_weight=wb)   # primal: n_samples >> n_features
            sfun = c2.decision_function
        elif arch == "mlp":
            net = WM.WMLP(hidden=(16,), seed=0, max_epochs=30, lr=1e-2, wd=h).fit(Z, y, wb, None, None)
            sfun = net.score
        else:
            raise ValueError(arch)
        raw = sfun
        sfun = lambda X_, f_=raw: np.nan_to_num(f_(X_), nan=0.0, posinf=0.0, neginf=0.0)   # a diverged fit -> constant scores
        s_ = sfun(Z)
        ref = np.sort(s_)
        out[h] = (P2._pct(ref, s_).astype(np.float32),
                  {g: P2._pct(ref, sfun(Ze[g])).astype(np.float32).reshape(len(SUBJ), -1) for g in evs})
    return out


def to_rates(pct_tr, pct_ev):
    rf = N.rate_fn(pct_tr)
    return {g: rf(p.ravel()).reshape(p.shape) for g, p in pct_ev.items()}


def curves(R, events, win=WIN):
    """Per-second-rule curve over nested.ALERTS. R: {g: (n, T) alert rates}. Returns recall, precision, fp_per_min."""
    mins, inw, allr, secs = [], [], [], 0
    for g, Rg in R.items():
        T = Rg.shape[1]
        y = np.zeros(T, bool)
        for e in events[g]:
            y[max(0, e - win[0]): e + win[1] + 1] = True
        allr.append(Rg.ravel()); inw.append(Rg[:, y].ravel()); secs += Rg.size
        for e in events[g]:
            mins.append(Rg[:, max(0, e - win[0]): e + win[1] + 1].min(1))
    A, I = np.sort(np.concatenate(allr)), np.sort(np.concatenate(inw))
    fl, tp = np.searchsorted(A, N.ALERTS, "right"), np.searchsorted(I, N.ALERTS, "right")
    mins = np.concatenate(mins) if mins else np.zeros(0)
    rec = (mins[:, None] <= N.ALERTS[None]).mean(0) if len(mins) else np.full(len(N.ALERTS), np.nan)
    prec = [float(t / f) if f else None for t, f in zip(tp, fl)]
    return dict(recall=[float(r) for r in rec], precision=prec, fp_per_min=[float((f - t) / (secs / 60)) for t, f in zip(tp, fl)])


def ap(R, events):
    return N.event_ap(curves(R, events))


def summary(R, events):
    c = curves(R, events)
    ok = [(p, f) for r, p, f in zip(c["recall"], c["precision"], c["fp_per_min"]) if p is not None and r >= 0.5]
    p50, f50 = max(ok) if ok else (np.nan, np.nan)
    return N.event_ap(c), p50, f50


# ------------------------------------------------------------------ one config
def run(cfg_name, members, target, log=print):
    """members: dict family-slot -> member, slots "p" (pupil) and/or "f" (fMRI or clock)."""
    t0 = time.time()
    events, weights = target.split("_")
    tg = AR.aligned_targets(events, weights)
    grids = {slot: ARCH[getattr(m, "arch", "logreg")][1][slot] for slot, m in members.items()}
    folds = []
    for test_g in D.GAMES:
        rest = [g for g in D.GAMES if g != test_g]
        splits = [tuple(p) for p in N.inner_pairs(rest)] + [("test", test_g)]
        fold = {}
        for sp in splits:
            tr = rest if sp[0] == "test" else [g for g in rest if g not in sp]
            evs = [test_g] if sp[0] == "test" else list(sp)
            for slot, m in members.items():
                st = m.fit(tr, tg)
                for hp in m.hps:
                    for C, v in fit_member(m, st, hp, grids[slot], getattr(m, "arch", "logreg"), tr, evs, tg).items():
                        fold[slot, json.dumps(hp), C, sp] = v
        folds.append((test_g, splits, fold))
        log(f"  [{target}] {cfg_name}: fold {test_g} done ({(time.time() - t0) / 60:.1f} min)")

    cands = {slot: [(json.dumps(hp), C) for hp in m.hps for C in grids[slot]] for slot, m in members.items()}
    fams = ([("pupil", "p")] if "p" in members else []) + ([("fmri", "f")] if "f" in members else []) + \
           ([("late", None)] if len(members) == 2 else [])

    def rates(fold, cand, sp, fam):
        if fam == "late":
            (hp_p, cp), (hp_f, cf), a = cand
            tp_, ep = fold["p", hp_p, cp, sp]
            tf_, ef = fold["f", hp_f, cf, sp]
            return to_rates(a * tp_ + (1 - a) * tf_, {g: a * ep[g] + (1 - a) * ef[g] for g in ep})
        slot = "p" if fam == "pupil" else "f"
        return to_rates(*fold[slot, cand[0], cand[1], sp])

    res = dict(config=cfg_name, target=target, members={k: f"{getattr(m, 'arch', 'logreg')}:{m.name}" for k, m in members.items()},
               grids={k: list(v) for k, v in grids.items()}, rows=[], sens={})
    preds = {}
    for ev_name, ev in EVAL.items():
        chosen = {(sel, f): [] for sel in RULES for f, _ in fams}
        sens = {f: {} for f, _ in fams}
        for test_g, splits, fold in folds:
            pairs = splits[:-1]
            scs = {}
            for fam, slot in fams:
                if fam == "late":
                    continue
                sc = {json.dumps(list(c)): [np.nan_to_num(ap(rates(fold, c, sp, fam), ev), nan=0.0) for sp in pairs] for c in cands[slot]}
                scs[fam] = sc
                for k, v in sc.items():
                    sens[fam].setdefault(k, []).append(float(np.mean(v)))
            for sel in RULES:
                pick = {}
                for fam, slot in fams:
                    if fam == "late":
                        continue
                    pick[fam] = N.select_hp(scs[fam], [json.dumps(list(c)) for c in cands[slot]], rule=sel)[0]
                    chosen[sel, fam].append(json.loads(pick[fam]))
                if len(members) == 2:
                    cp, cf = tuple(json.loads(pick["pupil"])), tuple(json.loads(pick["fmri"]))
                    sc = {str(a): [np.nan_to_num(ap(rates(fold, (cp, cf, a), sp, "late"), ev), nan=0.0) for sp in pairs] for a in ALPHAS}
                    if sel == "1se":
                        for k, v in sc.items():
                            sens["late"].setdefault(k, []).append(float(np.mean(v)))
                    a = float(N.select_hp(sc, [str(a) for a in ALPHAS], rule=sel)[0])
                    chosen[sel, "late"].append([list(cp), list(cf), a])
        res["sens"][ev_name] = {f: {k: float(np.mean(v)) for k, v in s_.items()} for f, s_ in sens.items()}
        for sel in RULES:
            for fam, _ in fams:
                ch = chosen[sel, fam]
                share, modal = N.stability(ch)
                for locked in (False, True):
                    rule = {("1se", False): "1se", ("1se", True): "locked", ("best", False): "best", ("best", True): "best_locked"}[sel, locked]
                    test_R, val_R = {}, []
                    for k, (test_g, splits, fold) in enumerate(folds):
                        c = modal if locked else ch[k]
                        c = (tuple(c[0]), tuple(c[1]), c[2]) if fam == "late" else tuple(c)
                        test_R.update(rates(fold, c, splits[-1], fam))
                        for sp in splits[:-1]:
                            val_R += [((test_g, g), r) for g, r in rates(fold, c, sp, fam).items()]
                    vdict = {f"{tg_}_{g}": r for (tg_, g), r in val_R}
                    vev = {f"{tg_}_{g}": ev[g] for (tg_, g), _ in val_R}
                    t_ap, t_p50, t_f50 = summary(test_R, ev)
                    v_ap = N.event_ap(curves(vdict, vev))
                    res["rows"].append(dict(config=cfg_name, target=target, family=fam, eval=ev_name, rule=rule, test_ap=t_ap,
                                            val_ap=v_ap, test_prec_r50=t_p50, test_fp_per_min_r50=t_f50,
                                            chosen=ch if not locked else [modal] * 9, stability=share,
                                            modal=modal, minutes=round((time.time() - t0) / 60, 2)))
                    preds.setdefault("_test_lists", {})[f"{fam}|{ev_name}|{rule}"] = test_R
                    preds.setdefault("_val_lists", {})[f"{fam}|{ev_name}|{rule}"] = vdict
    d = OUT / target
    (d / "preds").mkdir(parents=True, exist_ok=True)
    (d / f"{cfg_name}.json").write_text(json.dumps(res, default=float))
    arr = {}
    for key, R in preds["_test_lists"].items():
        for g, r in R.items():
            arr[f"test|{key}|{g}"] = r.astype(np.float16)
    for key, V in preds["_val_lists"].items():
        for k, r in V.items():
            arr[f"val|{key}|{k}"] = r.astype(np.float16)
    np.savez_compressed(d / "preds" / f"{cfg_name}.npz", **arr)
    for r in res["rows"]:
        if r["rule"] in ("1se", "best"):
            log(f"[{target}] {cfg_name:<44} {r['family']:<6} {r['rule']:<4} eval {r['eval']:<4} test {r['test_ap']:.3f} val {r['val_ap']:.3f} "
                f"| stab {r['stability']:.2f} modal {r['modal']}")
    return res


if __name__ == "__main__":
    from .grid3_plan import PHASES
    for target, name, members in PHASES[sys.argv[1]]():
        if (OUT / target / f"{name.replace('|', '__').replace(':', '-')}.json").exists() and "--force" not in sys.argv:
            print(f"skip {target} {name} (done)", flush=True)
            continue
        safe = name.replace("|", "__").replace(":", "-")
        run(safe, members, target, log=lambda s: print(s, flush=True))
