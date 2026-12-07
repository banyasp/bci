"""Paired block-bootstrap comparison of two configs' pooled test predictions.

AUPRC(A) - AUPRC(B) on the SAME resampled seconds (30 s blocks per game, shared across
subjects), so the shared variance (which games/events are easy) cancels.

    python -m experiments.paired
"""
import numpy as np
from sklearn.metrics import average_precision_score

from . import data as D
from . import evaluate as E

PRED_DIR = D.REPO / "results" / "preds_windows"


def load(name, seed=0):
    z = np.load(PRED_DIR / f"{name}_seed{seed}.npz")
    n = len(z["games"])
    return {(int(g), str(s)): z[f"score_{i}"] for i, (g, s) in enumerate(zip(z["games"], z["subjects"]))} if n else {}


def paired(a, b, win, n_boot=1000, seed=0):
    keys = sorted(set(a) & set(b))
    blocks = {}
    for g, s in keys:
        y = D.labels(g, *win)
        bidx = np.arange(len(y)) // E.BLOCK_S
        for blk in np.unique(bidx):
            m = bidx == blk
            B = blocks.setdefault((g, blk), [[], [], []])
            B[0].append(a[g, s][m]); B[1].append(b[g, s][m]); B[2].append(y[m])
    bk = list(blocks)

    def diff(sel):
        sa = np.concatenate([x for k in sel for x in blocks[k][0]])
        sb = np.concatenate([x for k in sel for x in blocks[k][1]])
        y = np.concatenate([x for k in sel for x in blocks[k][2]])
        return average_precision_score(y, sa) - average_precision_score(y, sb)

    point = diff(bk)
    rng = np.random.default_rng(seed)
    boots = np.array([diff([bk[i] for i in rng.integers(0, len(bk), len(bk))]) for _ in range(n_boot)])
    return point, *np.percentile(boots, [2.5, 97.5]), (boots <= 0).mean()


if __name__ == "__main__":
    WINS = {"det": (E.SCORE_PRE, E.SCORE_POST), "ant": (3, 0)}
    pairs = [
        # pupil + clock vs clock alone (same targets / side)
        ("logreg_clock+feat3_a2r0_gauss3", "clock_clock_a0r0_gauss3"),
        ("logreg_clock+feat3_a4r0_gauss3", "clock_clock_a0r0_gauss3"),
        ("logreg_clock+feat3_a2r2_gauss3", "clock_clock_a0r0_gauss3_both"),
        ("logreg_clock+feat3_a2r4_gauss3", "clock_clock_a0r0_gauss3_both"),
        # best pupil-only models vs clock alone
        ("svm_rbf_feat3_a2r0_gauss3", "clock_clock_a0r0_gauss3"),
        ("mlp_feat3_a2r0_gauss3", "clock_clock_a0r0_gauss3"),
        ("svm_rbf_feat3_a2r4_gauss3", "clock_clock_a0r0_gauss3_both"),
        # ML vs the no-ML threshold baseline, same window
        ("svm_rbf_feat3_a2r4_gauss3", "zlevel_zlevel_a2r4_gauss3"),
        ("mlp_feat3_a2r2_gauss3", "zlevel_zlevel_a2r2_gauss3"),
    ]
    for A, B in pairs:
        for k, win in WINS.items():
            d, lo, hi, p = paired(load(A), load(B), win)
            print(f"{k}  {A:<34} - {B:<30} {d:+.3f} ({lo:+.3f}, {hi:+.3f})  P(diff<=0) {p:.3f}")
