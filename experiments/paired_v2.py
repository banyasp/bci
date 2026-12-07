"""Paired bootstrap of the per-event test AP difference between two models with stored test predictions.
Two resampling units: games (9, coarse: only 7 have events) and viewers (14; games held fixed).

    python -m experiments.paired_v2 A@dirA B@dirB [...]     # dirs relative to results/, e.g. late__locked@stable
"""
import sys

import numpy as np

from . import data as D
from . import nested as N
from .pupil2 import load_preds


def boot(A, dA, B, dB, n_boot=300, seed=0, win=N.WINS["det"]):
    a, b = load_preds(A, dA), load_preds(B, dB)
    keys = sorted(set(a) & set(b))
    viewers = sorted({s for _, s in keys})
    ap = lambda ks, P: N.event_ap(N.curves([(g, -P[g, s]) for g, s in ks], win))
    d0 = ap(keys, a) - ap(keys, b)
    rng = np.random.default_rng(seed)
    out = {"diff": d0, "A": ap(keys, a), "B": ap(keys, b)}
    for unit in ("game", "viewer"):
        bs = []
        for _ in range(n_boot):
            if unit == "game":
                sel = rng.choice(D.GAMES, len(D.GAMES))
                if not any(D.N_EVENTS[g] for g in sel):
                    continue
                ks = [(g, s) for gg in sel for (g, s) in keys if g == gg]
            else:
                sel = rng.choice(viewers, len(viewers))
                ks = [(g, s) for ss in sel for (g, s) in keys if s == ss]
            bs.append(ap(ks, a) - ap(ks, b))
        bs = np.array(bs)
        out[unit] = (*np.percentile(bs, [2.5, 97.5]), float((bs <= 0).mean()))
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    for i in range(0, len(args), 2):
        (A, dA), (B, dB) = [x.split("@") for x in args[i:i + 2]]
        r = boot(A, "results/" + dA, B, "results/" + dB)
        print(f"{A} ({r['A']:.3f}) - {B} ({r['B']:.3f}) = {r['diff']:+.3f} | games 95% [{r['game'][0]:+.3f}, {r['game'][1]:+.3f}] P<=0 {r['game'][2]:.3f}"
              f" | viewers 95% [{r['viewer'][0]:+.3f}, {r['viewer'][1]:+.3f}] P<=0 {r['viewer'][2]:.3f}", flush=True)
