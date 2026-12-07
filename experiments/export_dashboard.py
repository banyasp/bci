"""Export result tables as JSON ({rows, meta}) for the results-explorer artifact.

    python -m experiments.export_dashboard      # writes results/dashboard/*.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import evaluate as E
from . import paired as P
from .run_windows import load_results

OUT = D.REPO / "results" / "dashboard"
CODE = Path(__file__).read_text()


def dump(name, rows, inputs):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = [{"label": "export_dashboard.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]
    clean = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()} for r in rows]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": clean, "meta": meta}, indent=0))
    print(name, len(rows))


def r3(x):
    return None if pd.isna(x) else round(float(x), 4)


INPUT_LABEL = {"feat3": "3 features / s", "raw20": "raw 20 Hz samples", "clock": "clock only",
               "zlevel": "pupil z-score", "clock+feat3": "clock + 3 features / s"}
MODEL_LABEL = {"logreg": "Logistic regression", "svm_linear": "Linear SVM", "svm_rbf": "RBF SVM", "rvm": "RVM",
               "mlp": "MLP 5-3-1", "stump": "Single feature > threshold", "mahal": "Mahalanobis outlier",
               "zlevel": "Pupil z-score > threshold", "clock": "Clock only (logreg)"}


def family(r):
    if r.kind == "clock":
        return "clock (no pupil)"
    if r.kind.startswith("clock+"):
        return "clock + pupil"
    if r.model in ("stump", "mahal", "zlevel"):
        return "no-ML baseline"
    return "ML model"


def window_type(r):
    if r.kind == "clock":
        return "none"
    if r.p_a == 0 and r.p_r == 0:
        return "tunnel"
    return "causal" if r.p_r == 0 else "semi-causal"


def grid_rows():
    d = load_results()
    keys = ["name", "model", "kind", "p_a", "p_r", "target", "side"]
    cols = [c for c in d.columns if c.startswith(("det_", "ant_"))] + ["val_auprc", "dims"]
    g = d.groupby(keys, dropna=False)
    agg = g[cols].mean().reset_index()
    agg["n_seeds"] = g.size().values
    rows = []
    for _, r in agg.iterrows():
        rows.append(dict(
            config=r["name"], model=MODEL_LABEL.get(r.model, r.model) if r.kind != "clock" else MODEL_LABEL["clock"],
            input=INPUT_LABEL.get(r.kind, r.kind), family=family(r), window_type=window_type(r),
            p_a=int(r.p_a), p_r=int(r.p_r), window=f"-{int(r.p_a)}..+{int(r.p_r)} s" if r.kind != "clock" else "n/a",
            target=r.target, credit=("backward only" if r.side == "left" else "both sides"),
            dims=int(r.dims), n_seeds=int(r.n_seeds), val_auprc=r3(r.val_auprc),
            det_auprc=r3(r.det_auprc), det_lo=r3(r.det_auprc_lo), det_hi=r3(r.det_auprc_hi),
            det_lift=r3(r.det_auprc / r.det_base_rate), det_rec1fa=r3(r.det_recall_at_1fa),
            det_recall=r3(r.det_recall), det_precision=r3(r.det_precision), det_fa_min=r3(r.det_fa_per_min),
            ant_auprc=r3(r.ant_auprc), ant_lo=r3(r.ant_auprc_lo), ant_hi=r3(r.ant_auprc_hi),
            ant_lift=r3(r.ant_auprc / r.ant_base_rate), ant_rec1fa=r3(r.ant_recall_at_1fa),
            det_base=r3(r.det_base_rate), ant_base=r3(r.ant_base_rate)))
    return rows


PAIRS = [
    ("Clock + pupil (causal, 2 s back) vs clock", "logreg_clock+feat3_a2r0_gauss3", "clock_clock_a0r0_gauss3"),
    ("Clock + pupil (causal, 4 s back) vs clock", "logreg_clock+feat3_a4r0_gauss3", "clock_clock_a0r0_gauss3"),
    ("Clock + pupil (-2..+2 s) vs clock", "logreg_clock+feat3_a2r2_gauss3", "clock_clock_a0r0_gauss3_both"),
    ("Clock + pupil (-2..+4 s) vs clock", "logreg_clock+feat3_a2r4_gauss3", "clock_clock_a0r0_gauss3_both"),
    ("RBF SVM pupil only (causal, 2 s back) vs clock", "svm_rbf_feat3_a2r0_gauss3", "clock_clock_a0r0_gauss3"),
    ("MLP pupil only (causal, 2 s back) vs clock", "mlp_feat3_a2r0_gauss3", "clock_clock_a0r0_gauss3"),
    ("RBF SVM pupil only (-2..+4 s) vs clock", "svm_rbf_feat3_a2r4_gauss3", "clock_clock_a0r0_gauss3_both"),
    ("RBF SVM (-2..+4 s) vs pupil z-score (same window)", "svm_rbf_feat3_a2r4_gauss3", "zlevel_zlevel_a2r4_gauss3"),
    ("MLP (-2..+2 s) vs pupil z-score (same window)", "mlp_feat3_a2r2_gauss3", "zlevel_zlevel_a2r2_gauss3"),
    ("RBF SVM (causal, 2 s back) vs pupil z-score (same window)", "svm_rbf_feat3_a2r0_gauss3", "zlevel_zlevel_a2r0_gauss3"),
]


def paired_rows():
    rows = []
    wins = {"detection": (E.SCORE_PRE, E.SCORE_POST), "anticipation": (3, 0)}
    for label, a, b in PAIRS:
        A, B = P.load(a), P.load(b)
        for k, win in wins.items():
            d, lo, hi, p = P.paired(A, B, win)
            rows.append(dict(comparison=label, scoring=k, key=f"{label} | {k}", model_a=a, model_b=b,
                             diff=r3(d), lo=r3(lo), hi=r3(hi), p_not_better=r3(p)))
    return rows


def fold_rows():
    rows = []
    for test, val, train in E.outer_folds():
        rows.append(dict(test_game=test, val_games=" & ".join(map(str, val)), train_games=", ".join(map(str, train)),
                         test_events=D.N_EVENTS[test], val_events=sum(D.N_EVENTS[g] for g in val),
                         train_events=sum(D.N_EVENTS[g] for g in train)))
    return rows


def game_rows():
    return [dict(game=g, length_s=D.T[g], events=D.N_EVENTS[g],
                 event_times=", ".join(str(int(e)) for e in D.EVENTS[g])) for g in D.GAMES]


EARLIER = {"base_time": "Clock only (time in clip)", "base_stimulus": "On-screen motion + luminance",
           "lr_feat3_nwin3": "Logreg, Dylan's 3 features x 3 windows", "lr_feat3_nwin1": "Logreg, Dylan's 3 features",
           "lr_trace2hz_L5": "Logreg, 5 s trace at 2 Hz", "logreg_time_plus_best": "Logreg, clock + 3 features x 3 windows",
           "svm_rbf_best": "RBF SVM, 3 features x 3 windows", "mlp_best": "MLP, 3 features x 3 windows",
           "mlp_feat3": "MLP, Dylan's 3 features", "rnn_2hz": "RNN on 2 Hz trace", "gru_2hz": "GRU on 2 Hz trace",
           "matched_best": "Matched filter", "lda_best": "LDA"}


def earlier_rows():
    d = pd.read_csv(D.REPO / "results" / "ablations.csv")
    rows = []
    for name, g in d.groupby("name"):
        rows.append(dict(config=name, description=EARLIER.get(name, name), stage=int(g.stage.iloc[0]),
                         label_window=g.label.iloc[0], n_seeds=len(g), val_auprc=r3(g.val_auprc.mean()),
                         det_auprc=r3(g.auprc.mean()), det_lo=r3(g.auprc_lo.mean()), det_hi=r3(g.auprc_hi.mean()),
                         det_rec1fa=r3(g.recall_at_1fa.mean())))
    return rows


if __name__ == "__main__":
    dump("grid", grid_rows(), "results/windows/full_*.csv (one row per config, mean over seeds)")
    dump("paired", paired_rows(), "results/preds_windows/*.npz (pooled test scores, seed 0)")
    dump("folds", fold_rows(), "experiments/evaluate.py outer_folds()")
    dump("games", game_rows(), "possessions.csv (events: |dWP| >= 0.10), g1_per_second_9games.csv")
    dump("earlier", earlier_rows(), "results/ablations.csv (first harness: stages 0-2)")
