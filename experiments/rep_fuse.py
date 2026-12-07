"""Late fusion of two cached members of the representation study (pupil + an fMRI representation).

    python -m experiments.rep_fuse pupil corrca_schaefer215_a0r6 [more fMRI members ...]

Same scheme as experiments/fusion.Late: each member's score becomes its percentile among its own training-set scores,
mixed as alpha * pupil + (1 - alpha) * fMRI. Each member's hyperparameters were already chosen inside the inner loop
of its own run (1-SE rule, rep_core.run); alpha in {0, .25, .5, .75, 1} is chosen per outer fold on the same 4 inner
validation pairs (mean per-second validation AUPRC). Default: 1-SE rule with the order of experiments/stable.py
(0.5 = equal mix first, then 0.25, 0.75, 0, 1), as for the protocol-v2 baselines; rule "best" -> name suffix __abest.
alpha = 0 (fMRI only) and 1 (pupil only) are allowed answers. Thresholds: alert rate of the mixed training scores.
"""
import json
import pickle
import sys

import numpy as np

from . import nested as N
from . import pupil2 as P2
from . import wmodels as WM
from .rep_core import OUT, TGT, save, summarize

ALPHAS = (0.5, 0.25, 0.75, 0.0, 1.0)                    # stable.ALPHA_ORDER (simplest first)


def _mix(ra, sa, rb, sb, a):
    return a * P2._pct(ra, sa) + (1 - a) * P2._pct(rb, sb)


def fuse(a_name, b_name, out_name=None, alphas=ALPHAS, rule="1se"):
    out_name = out_name or f"late_{a_name}+{b_name}" + ("" if rule == "1se" else "__abest")
    A = pickle.load(open(OUT / "cache" / f"{a_name}.pkl", "rb"))
    B = pickle.load(open(OUT / "cache" / f"{b_name}.pkl", "rb"))
    test_preds, val_preds, val_ids, records = [], [], [], []
    for fa, fb in zip(A, B):
        tg = fa["test_game"]
        assert tg == fb["test_game"]
        scores = {str(a): [] for a in alphas}
        for ia, ib in zip(fa["inner"], fb["inner"]):
            assert ia["pair"] == ib["pair"] and len(ia["ref"]) == len(ib["ref"])
            ra, rb = np.sort(ia["ref"]), np.sort(ib["ref"])
            keys = list(ia["val"])
            y = np.concatenate([TGT[g][0] for g, _ in keys])
            for a in alphas:
                s = np.concatenate([_mix(ra, ia["val"][k], rb, ib["val"][k], a) for k in keys])
                scores[str(a)].append(WM._auprc(y, s))
        ch, info = N.select_hp(scores, [str(a) for a in alphas], rule=rule)
        a = float(ch)
        records.append(dict(test_game=tg, inner_scores=scores, chosen=a, members=[fa["chosen"], fb["chosen"]],
                            **{k: v for k, v in info.items() if k != "best"}))
        for ia, ib in zip(fa["inner"], fb["inner"]):
            ra, rb = np.sort(ia["ref"]), np.sort(ib["ref"])
            rf = N.rate_fn(_mix(ra, ia["ref"], rb, ib["ref"], a))
            for k in ia["val"]:
                val_preds.append((k[0], rf(_mix(ra, ia["val"][k], rb, ib["val"][k], a))))
                val_ids.append((tg, k[0], k[1]))
        (ta, sa), (tb, sb) = fa["test"], fb["test"]
        ra, rb = np.sort(ta), np.sort(tb)
        rf = N.rate_fn(_mix(ra, ta, rb, tb, a))
        test_preds += [(k[0], k[1], rf(_mix(ra, sa[k], rb, sb[k], a))) for k in sa]
    alphas_ch = [r["chosen"] for r in records]
    share, mode = N.stability(alphas_ch)
    m_stab = [N.stability([json.loads(r["members"][i]) for r in records])[0] for i in (0, 1)]
    row = dict(name=out_name, base=out_name, rule=f"1se members, {rule} alpha", desc=f"late fusion {a_name} + {b_name}",
               chosen=json.dumps(alphas_ch), stability=share, stable=share >= 8 / 9 - 1e-9, mode=json.dumps(mode),
               member_stability=json.dumps(m_stab))
    r2, cv = summarize(test_preds, val_preds)
    row.update(r2)
    save(out_name, row, cv, records, test_preds, val_preds, val_ids)
    print(f"{out_name:<50} test {row['det_event_ap']:.3f} val {row['det_event_ap_val']:.3f} | ant "
          f"{row['ant_event_ap']:.3f} | P@R50 {row['prec_at_r50']} FA/min {row['fa_min_at_r50']} | chunk "
          f"{row['det_event_ap_chunk']:.3f} | alpha {alphas_ch} | member stab {m_stab}", flush=True)
    return row


if __name__ == "__main__":
    if sys.argv[1] == "locked":                       # rep_fuse locked PUPIL FMRI ALPHA OUTNAME: one alpha everywhere
        fuse(sys.argv[2], sys.argv[3], out_name=sys.argv[5], alphas=(float(sys.argv[4]),))
        sys.exit()
    for b in sys.argv[2:]:
        fuse(sys.argv[1], b)
        fuse(sys.argv[1], b, rule="best")
