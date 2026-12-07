"""Anchored-window ablation: input kind x window (p_a, p_r) x target scheme x model.

    python -m experiments.run_windows                           # full grid, one process
    python -m experiments.run_windows --worker 0 --nworkers 4   # split the grid over processes
    python -m experiments.run_windows --quick --match a2r2      # smoke test

Same nested CV and threshold rule as experiments.run: outer = each game is the test game once;
2 validation games pick hyperparameters (validation AUPRC against the config's OWN training
targets) and the decision threshold. Every config is scored against two FIXED windows,
whatever its training targets were:
    det_*  detection    event -2 .. +5 s   (the window used throughout the project)
    ant_*  anticipation event -3 .. 0 s    (a detection after the event counts as a false alarm)
Causal windows (p_r = 0) get one-sided targets (credit only for anchors at or before the event).
Rows go to results/windows/full_w{worker}.csv (load_results() concatenates them); pooled test
scores to results/preds_windows/.

Models: logreg, svm_linear, svm_rbf, rvm, mlp (3 seeds) on the window input, plus no-ML baselines:
    stump   best single input dimension (and sign) > threshold
    mahal   Mahalanobis distance from the training data (pure outlier score, no labels)
    zlevel  window mean pupil z-scored against the previous 30 s, > threshold
    clock   logistic regression on time in clip only (no pupil)
    logreg on clock+feat3: clock + pupil window, to test what the pupil adds beyond the clock
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import data as D
from . import evaluate as E
from . import windowed as W
from . import wmodels as WM

OUT = D.REPO / "results"
MODELS = ("logreg", "svm_linear", "svm_rbf", "rvm", "mlp", "stump", "mahal")
SEEDS = {"mlp": (0, 1, 2)}           # the other models are deterministic given the data (seed 0)
TARGETS = {"exact": dict(scheme="exact"),
           "box3": dict(scheme="box", B=3),
           "gauss3": dict(scheme="gauss", B=3, sigma=1.5)}
EVAL_WINDOWS = {"det": (E.SCORE_PRE, E.SCORE_POST), "ant": (3, 0)}
WINDOWS = {"feat3": [(0, 0), (2, 0), (4, 0), (2, 2), (2, 4)],
           "raw20": [(0, 0), (2, 0), (2, 2)]}


def side_of(p_r):
    return "left" if p_r == 0 else "both"


def configs():
    cfgs = []

    def add(model, kind, p_a, p_r, tname, side, seed=0):
        tag = "" if side == side_of(p_r) else f"_{side}"
        cfgs.append(dict(name=f"{model}_{kind}_a{p_a}r{p_r}_{tname}{tag}", model=model, kind=kind, p_a=p_a,
                         p_r=p_r, target=tname, side=side, seed=seed))

    for tname in TARGETS:
        for kind, ws in WINDOWS.items():
            for p_a, p_r in ws:
                for model in MODELS:
                    for seed in SEEDS.get(model, (0,)):
                        add(model, kind, p_a, p_r, tname, side_of(p_r), seed)
        for p_a, p_r in WINDOWS["feat3"]:
            add("zlevel", "zlevel", p_a, p_r, tname, side_of(p_r))
        for side in ("left", "both"):
            add("clock", "clock", 0, 0, tname, side)
    # MLP, second try: lr 1e-3, validation checked every epoch, 5 seeds averaged (gaussian targets)
    for kind, ws in WINDOWS.items():
        for p_a, p_r in ws:
            add("mlp_v2", kind, p_a, p_r, "gauss3", side_of(p_r))
    # clock + pupil: does the pupil add anything beyond time in clip? (logreg, gaussian targets)
    for p_a, p_r in WINDOWS["feat3"]:
        add("logreg", "clock+feat3", p_a, p_r, "gauss3", side_of(p_r))
    return cfgs


def make_input(seq, c):
    if c["kind"] == "zlevel":
        return W.zlevel_input(seq, c["p_a"], c["p_r"])
    if c["kind"] == "clock":
        return D.rep_time(seq)
    if c["kind"].startswith("clock+"):
        return np.concatenate([D.rep_time(seq), W.window_input(seq, c["kind"][6:], c["p_a"], c["p_r"])], 1)
    return W.window_input(seq, c["kind"], c["p_a"], c["p_r"])


def run_config(c, quick=False):
    t0 = time.time()
    seqs = D.load_sequences("individual")
    X = {(s.game, s.subject): make_input(s, c) for s in seqs}
    tgt = {g: W.targets(g, side=c["side"], **TARGETS[c["target"]]) for g in D.GAMES}
    model = {"zlevel": "stump", "clock": "logreg"}.get(c["model"], c["model"])
    test_preds, thr, val_auprcs, extra = [], {k: {} for k in EVAL_WINDOWS}, [], []
    for test_g, val_g, train_g in E.outer_folds():
        tr = [s for s in seqs if s.game in train_g]
        va = [s for s in seqs if s.game in val_g]
        te = [s for s in seqs if s.game == test_g]
        Xtr = np.concatenate([X[s.game, s.subject] for s in tr])
        ytr = np.concatenate([tgt[s.game][0] for s in tr])
        wtr = W.balance(ytr, np.concatenate([tgt[s.game][1] for s in tr]))
        yva = np.concatenate([tgt[s.game][0] for s in va])          # selection on the config's own targets
        m = WM.make(model, seed=c["seed"], quick=quick)
        m.fit(Xtr, ytr, wtr, np.concatenate([X[s.game, s.subject] for s in va]), yva)
        sv = [m.score(X[s.game, s.subject]) for s in va]
        for k, win in EVAL_WINDOWS.items():
            thr[k][test_g] = E.choose_threshold([(s.game, sc) for s, sc in zip(va, sv)], win)
        val_auprcs.append(average_precision_score(yva, np.concatenate(sv)))
        test_preds += [(s.game, s.subject, m.score(X[s.game, s.subject])) for s in te]
        extra.append(getattr(m, "n_relevance", getattr(m, "C", np.nan)))
    row = dict(c, dims=next(iter(X.values())).shape[1], latency_s=c["p_r"], val_auprc=float(np.mean(val_auprcs)),
               hparam=json.dumps([float(e) for e in extra]))
    for k, win in EVAL_WINDOWS.items():
        row.update({f"{k}_{key}": v for key, v in E.evaluate(test_preds, thr[k], seed=c["seed"], win=win).items()})
    row["minutes"] = round((time.time() - t0) / 60, 2)
    (OUT / "preds_windows").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "preds_windows" / f"{c['name']}_seed{c['seed']}.npz",
                        games=np.array([g for g, _, _ in test_preds]), subjects=np.array([s for _, s, _ in test_preds]),
                        **{f"score_{i}": sc for i, (_, _, sc) in enumerate(test_preds)},
                        thresholds=json.dumps({k: {int(g): float(v) for g, v in t.items()} for k, t in thr.items()}))
    return row


def load_results(quick=False):
    fs = sorted((OUT / "windows").glob(f"{'quick' if quick else 'full'}_*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def done_set(csv):
    if not csv.exists():
        return set()
    df = pd.read_csv(csv, on_bad_lines="skip")
    return set(zip(df.name, df.seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--match", default=None, help="only configs whose name contains this")
    ap.add_argument("--csv", default=None, help="CSV name under results/windows/ (default: per worker)")
    args = ap.parse_args()
    # one CSV per worker (no concurrent appends); load_results() concatenates them
    csv = OUT / "windows" / (args.csv or f"{'quick' if args.quick else 'full'}_w{args.worker}.csv")
    csv.parent.mkdir(parents=True, exist_ok=True)
    cfgs = [c for c in configs() if args.match is None or args.match in c["name"]]
    rng = np.random.default_rng(0)
    cfgs = [cfgs[i] for i in rng.permutation(len(cfgs))]          # spread slow models over workers
    cfgs = cfgs[args.worker::args.nworkers][:args.limit]
    done = done_set(csv)
    print(f"worker {args.worker}/{args.nworkers}: {len(cfgs)} configs, {sum((c['name'], c['seed']) in done for c in cfgs)} done",
          flush=True)
    for c in cfgs:
        if (c["name"], c["seed"]) in done:
            continue
        row = run_config(c, quick=args.quick)
        OUT.mkdir(exist_ok=True)
        pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        msg = " | ".join(f"{k} AUPRC {row[k + '_auprc']:.3f} ({row[k + '_auprc_lo']:.3f}-{row[k + '_auprc_hi']:.3f}) "
                         f"rec@1FA {row[k + '_recall_at_1fa']:.2f}" for k in EVAL_WINDOWS)
        print(f"{c['name']:<38} seed{c['seed']} d={row['dims']:<3} | {msg} | val {row['val_auprc']:.3f} | "
              f"{row['minutes']}m", flush=True)


if __name__ == "__main__":
    main()
