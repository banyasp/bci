"""Final models of the grid3 winners: fit each category's best recipe (its modal setting) on all 9 games, read what it
responds to, and export data for the model library.

    python -m experiments.grid3_final EVAL      # EVAL = main (big swings) or all (all plays); after grid3_summary
        -> results/grid3/final/<category>.json, figures/final_<eval>_<category>.png, results/grid3/final/boundary_<eval>.json

For each member (pupil, fMRI) of the chosen config: refit on all 126 viewer x game streams with the chosen training
target and the modal hyperparameters; report the weights w and the activation pattern a = cov(z_j, score) (Haufe 2014)
on standardized inputs, its stability across the 9 outer-fold refits (Pearson r, fold vs all games), and for fMRI the
pattern aggregated per Yeo-7 network (Schaefer) or listed per region (HO, top-k: which regions were kept).
Boundary data (late models): each second's pupil and fMRI percentiles under the final fit (IN-SAMPLE, for
illustration), labelled big-swing window / other-play window / neither, subsampled; and alpha.
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import aligned_run as AR
from . import data as D
from . import grid3 as G
from . import grid3_plan as GP
from . import pupil2 as P2
from . import tgt_common as TC
from . import windowed as W
from .rep_core import atlas

OUT = D.REPO / "results" / "grid3" / "final"
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Subcortical"]


def member_from(name):
    """Rebuild a member object from its config-name part, e.g. 'logreg-schaefer215_a0r6'."""
    arch, rest = name.split("-", 1)
    import re
    if rest.startswith("pupil_"):
        pa, pr = map(int, re.match(r"pupil_a(\d+)r(\d+)", rest).groups()); m = G.Pupil(pa, pr)
    elif rest.startswith("corrca"):
        Ks = tuple(map(int, re.search(r"_K([\d-]+)_", rest).group(1).split("-"))); m = G.Corr(Ks)
    elif rest.startswith("top_"):
        at, ks, pa, pr = re.match(r"top_(\w+?)_k([\d-]+)_a(\d+)r(\d+)", rest).groups()
        m = G.TopK(at, tuple(map(int, ks.split("-"))), int(pa), int(pr))
    elif rest.startswith("clock"):
        m = G.Clock()
    else:
        at, pa, pr = re.match(r"(\w+?)_a(\d+)r(\d+)", rest).groups(); m = G.Atlas(at, int(pa), int(pr))
    m.arch = arch
    return m


def fit_one(m, hp, h, games, tg):
    st = m.fit(games, tg)
    d = m.features(st, hp, games[0]).shape[-1]
    X = np.concatenate([m.features(st, hp, g).reshape(-1, d) for g in games])
    y = np.concatenate([np.tile(tg[g][0], len(G.SUBJ)) for g in games])
    wb = W.balance(y, np.concatenate([np.tile(tg[g][1], len(G.SUBJ)) for g in games]))
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    from sklearn.kernel_approximation import Nystroem
    from sklearn.svm import LinearSVC
    from . import wmodels as WM
    w_, b_ = None, None
    if m.arch == "logreg":
        clf = LogisticRegression(C=h, max_iter=3000).fit(Z, y, sample_weight=wb)
        s = clf.decision_function(Z); w_, b_ = clf.coef_.ravel(), float(clf.intercept_[0])
    elif m.arch == "svm_lin":
        clf = LinearSVC(C=h, dual=False, max_iter=5000).fit(Z, y, sample_weight=wb)
        s = clf.decision_function(Z); w_, b_ = clf.coef_.ravel(), float(clf.intercept_[0])
    elif m.arch == "svm_rbf":
        ny = Nystroem(gamma=1.0 / Z.shape[1], n_components=300, random_state=0).fit(Z)
        clf = LinearSVC(C=h, dual=False, max_iter=5000).fit(ny.transform(Z), y, sample_weight=wb)
        s = clf.decision_function(ny.transform(Z))
    elif m.arch == "mlp":
        clf = WM.WMLP(hidden=(16,), seed=0, max_epochs=30, lr=1e-2, wd=h).fit(Z, y, wb, None, None)
        s = clf.score(Z)
    else:
        raise ValueError(m.arch)
    a = ((Z - Z.mean(0)) * (s - s.mean())[:, None]).mean(0)       # activation pattern cov(z_j, score); any architecture
    w_ = np.zeros(Z.shape[1]) if w_ is None else w_                # weights only exist for linear members
    return dict(st=st, w=w_, b=b_ if b_ is not None else 0.0, a=a / np.abs(a).max(), sc=sc, clf=clf, d=d, s=s)


def describe(m, st, hp, a):
    """Human-readable layout of a member's pattern."""
    if isinstance(m, G.Pupil):
        L = m.pa + m.pr + 1
        return dict(kind="pupil", level=float(a[0]), chunks=a[1:].reshape(L, 3).round(4).tolist(),
                    chunk_seconds=list(range(-m.pa, m.pr + 1)), features=["peak", "slope", "area"])
    if isinstance(m, (G.Atlas, G.TopK)):
        at = m.at
        names = [str(n) for n in np.load(D.REPO / f"data/fmri_registered/{at}/names.npy", allow_pickle=True)]
        if at == "ho69":
            from . import fmri_data as F
            names = list(F.names("ho69"))
        idx = list(range(len(names))) if isinstance(m, G.Atlas) else [int(i) for i in st[:hp]]
        L = m.pa + m.pr + 1
        A = a.reshape(L, len(idx))
        out = dict(kind="regions", atlas=at, seconds=list(range(-m.pa, m.pr + 1)),
                   regions=[names[i] for i in idx], pattern=A.round(4).tolist())
        if at == "schaefer215" and isinstance(m, G.Atlas):      # top-k: show the chosen regions themselves
            net = np.array(["Subcortical" if names[i].startswith("sub_") else names[i].split("_")[1] for i in idx])
            out["network_by_second"] = {k: [float(A[l, net == k].mean()) if (net == k).any() else None for l in range(L)] for k in NETS}
        return out
    if isinstance(m, G.Corr):
        L = m.r.p_a + m.r.p_r + 1
        return dict(kind="components", K=hp, seconds=list(range(-m.r.p_a, m.r.p_r + 1)), pattern=a.reshape(L, hp).round(4).tolist(),
                    rho=[float(r) for r in st["rho"][:hp]])
    return dict(kind="other")


def main(ev):
    best = json.loads((D.REPO / "results/grid3/best.json").read_text())[ev]
    OUT.mkdir(parents=True, exist_ok=True)
    done = {}
    for cat, b in best.items():
        if cat == "random" or "unconstrained" in cat or b is None:
            continue
        key = (b["config"], b["target"], b["family"])
        if key in done:
            (OUT / f"{ev}_{cat}.json").write_text(json.dumps(dict(done[key], category=cat)))
            continue
        tg = AR.aligned_targets(*b["target"].split("_"))
        parts = b["config"].split("__")
        members = {}
        for p in parts:
            m = member_from(p)
            members["p" if isinstance(m, G.Pupil) else "f"] = m
        modal = b["modal"]
        use = {"pupil": {"p": modal}, "fmri": {"f": modal}, "late": {"p": modal[0], "f": modal[1]}}[b["family"]]
        res = dict(category=cat, eval=ev, config=b["config"], family=b["family"], target=b["target"], modal=modal, rule=b.get("rule"),
                   val_ap=b["val_ap"], test_ap=b["test_ap"], locked_test_ap=b.get("locked_test_ap"), members={})
        fits = {}
        for slot, (hpj, h) in use.items():
            m = members[slot]
            hp = json.loads(hpj)
            f = fit_one(m, hp, h, D.GAMES, tg)
            stab, overlap = [], []
            for t in D.GAMES:
                ff = fit_one(m, hp, h, [g for g in D.GAMES if g != t], tg)
                if isinstance(m, G.TopK):            # regions can differ between refits: compare the chosen SETS
                    a_, b_ = set(map(int, f["st"][:hp])), set(map(int, ff["st"][:hp]))
                    overlap.append(len(a_ & b_) / len(a_ | b_))
                    stab.append(overlap[-1])
                else:                                # CorrCA components have an arbitrary sign: compare |r|
                    r_ = float(np.corrcoef(f["a"], ff["a"])[0, 1])
                    stab.append(abs(r_) if isinstance(m, G.Corr) else r_)
            fits[slot] = f
            res["members"][slot] = dict(name=m.name, arch=m.arch, hp=hp, C=h, dims=int(f["d"]), intercept=f["b"],
                                        stability_kind=("region-set overlap (Jaccard) across fold refits" if isinstance(m, G.TopK) else
                                                        "|r| of activation patterns (component sign is arbitrary)" if isinstance(m, G.Corr) else
                                                        "r of activation patterns, fold refit vs all games"),
                                        weights=f["w"].round(5).tolist(), stability=stab, layout=describe(m, f["st"], hp, f["a"]))
            print(f"[{ev}] {cat}: {slot} {m.name} hp={hp} C={h} dims={f['d']} stability r {min(stab):.3f}..{max(stab):.3f}", flush=True)
        if b["family"] == "late":
            res["alpha"] = modal[2]
            # boundary data: in-sample percentiles of each member's score, by second, with labels
            pp, pf = [np.searchsorted(np.sort(fits[s]["s"]), fits[s]["s"], "right") / len(fits[s]["s"]) for s in ("p", "f")]
            lab = []
            big, allp = TC.event_times("main"), TC.event_times("all")
            for g in D.GAMES:
                yb, ya = np.zeros(D.T[g], int), np.zeros(D.T[g], int)
                for e in big[g]:
                    yb[max(0, e - 2): e + 6] = 1
                for e in allp[g]:
                    ya[max(0, e - 2): e + 6] = 1
                lab.append(np.tile(np.where(yb == 1, 2, np.where(ya == 1, 1, 0)), len(G.SUBJ)))
            lab = np.concatenate(lab)
            rng = np.random.default_rng(0)
            keep = np.r_[np.flatnonzero(lab == 2), rng.choice(np.flatnonzero(lab == 1), 2500, replace=False),
                         rng.choice(np.flatnonzero(lab == 0), 3500, replace=False)]
            mixed = modal[2] * pp + (1 - modal[2]) * pf
            bins = np.linspace(0, 1, 41)
            hist = [np.histogram2d(pp[lab == k], pf[lab == k], bins=[bins, bins])[0].astype(int).tolist() for k in (0, 1, 2)]
            res["boundary"] = dict(alpha=modal[2], hist=hist, points=[[round(float(pp[i]), 4), round(float(pf[i]), 4), int(lab[i])] for i in keep],
                                   mixed_quantiles=np.quantile(mixed, np.linspace(0, 1, 201)).round(5).tolist(),
                                   note="in-sample percentiles of the final fit (all 9 games); label 2 = inside a big-swing window, "
                                        "1 = inside another play's window, 0 = neither; all big-swing seconds, 2,500 and 3,500 sampled others")
        done[key] = res
        (OUT / f"{ev}_{cat}.json").write_text(json.dumps(res))
    print("done", ev)


if __name__ == "__main__":
    main(sys.argv[1])
