"""Protocol v2 (experiments/PROTOCOL.md section 8) for the headline pupil / fMRI / pupil + fMRI models of
experiments/fusion.py: stable hyperparameter choices and locked-specification checks.

    python -m experiments.stable 1se    NAME[,NAME...]   # 1-SE choice per outer fold, from the stored inner scores
    python -m experiments.stable locked NAME[,NAME...]   # one fixed setting (the modal 1-SE choice) in every fold

Both re-use the inner-loop validation scores that fusion.run_config stored in results/fusion/hparams/{name}.json
(every candidate x 4 inner pairs x 9 outer folds), so only the chosen setting is refitted:
  - inner fits of the chosen setting (for the validation curves),
  - the outer refit on all 8 training games (for the test predictions).
Outputs go to results/stable/ (rows_{mode}.csv, curves/, preds/, hparams/), named {name}__{mode}.

Ordering "simplest first" for the 1-SE rule:
  C (logistic regression / SVM): ascending (smaller C = stronger regularisation).
  late fusion (C_pupil, C_fmri, alpha): each member's C by the 1-SE rule on that member alone (alpha = 1 gives the pupil
  member's validation score, alpha = 0 the fMRI member's), then alpha by the 1-SE rule among the mixes of the two chosen
  members, ordered 0.5 (equal mix, the default), 0.25, 0.75, 0, 1.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from . import data as D
from . import fusion as FU
from . import nested as N
from . import windowed as W

OUT = D.REPO / "results" / "stable"
ALPHA_ORDER = (0.5, 0.25, 0.75, 0.0, 1.0)


def _key(h):
    return str(tuple(h)) if isinstance(h, list) else str(h)


def choose(rec, c):
    """1-SE choice for one outer fold from its stored inner scores."""
    sc = rec["inner_scores"]
    if c["fusion"] != "late":
        order = sorted(rec["candidates"])
        return N.select_hp({str(h): sc[str(h)] for h in order}, order)[0]
    cands = [tuple(h) for h in rec["candidates"]]
    cps, cfs = sorted({h[0] for h in cands}), sorted({h[1] for h in cands})
    s = lambda h: sc[str(h)]
    cp = N.select_hp({str(p): s((p, cfs[0], 1.0)) for p in cps}, cps)[0]       # alpha = 1: pupil member alone
    cf = N.select_hp({str(f): s((cps[0], f, 0.0)) for f in cfs}, cfs)[0]       # alpha = 0: fMRI member alone
    a = N.select_hp({str(a): s((cp, cf, a)) for a in ALPHA_ORDER}, list(ALPHA_ORDER))[0]
    return (cp, cf, a)


def refit(c, chosen, mode):
    """Nested-CV outputs for config c with the setting chosen[k] in outer fold k (no inner search)."""
    t0 = time.time()
    keys, X = FU.inputs(c)
    tgt = {g: W.targets(g, side="both", **N.TARGET) for g in D.GAMES}
    d_pupil = FU.pupil_input(keys[0][0], keys[0][1]).shape[1] if c["pupil"] else None

    def stack(games):
        ks = [k for k in keys if k[0] in games]
        return (ks, np.concatenate([X[k] for k in ks]), np.concatenate([tgt[k[0]][0] for k in ks]),
                np.concatenate([tgt[k[0]][1] for k in ks]))

    test_preds, val_preds, val_ids = [], [], []
    for k, test_g in enumerate(D.GAMES):
        h = tuple(chosen[k]) if isinstance(chosen[k], (list, tuple)) else chosen[k]
        rest = [g for g in D.GAMES if g != test_g]
        for pair in N.inner_pairs(rest):
            _, Xtr, ytr, wtr = stack([g for g in rest if g not in pair])
            vks = [kk for kk in keys if kk[0] in pair]
            res = FU.fit_predict(c, [h], Xtr, ytr, W.balance(ytr, wtr), [X[kk] for kk in vks], d_pupil)
            rf = N.rate_fn(res[h][0])
            val_preds += [(kk[0], rf(s)) for kk, s in zip(vks, res[h][1])]
            val_ids += [(test_g, kk[0], kk[1]) for kk in vks]
        tks = [kk for kk in keys if kk[0] == test_g]
        _, Xtr, ytr, wtr = stack(rest)
        res = FU.fit_predict(c, [h], Xtr, ytr, W.balance(ytr, wtr), [X[kk] for kk in tks], d_pupil)
        rf = N.rate_fn(res[h][0])
        test_preds += [(kk[0], kk[1], rf(s)) for kk, s in zip(tks, res[h][1])]
    share, mode_h = N.stability([list(h) if isinstance(h, tuple) else h for h in chosen])
    name = f"{c['name']}__{mode}"
    row = dict(name=name, base=c["name"], mode=mode, fusion=c["fusion"], model=c["model"], group=c["group"],
               pupil=c["pupil"], atlas=c["atlas"] or "", hp_chosen=json.dumps([list(h) if isinstance(h, tuple) else h for h in chosen]),
               stability=share, modal_setting=json.dumps(mode_h), stable=share >= 8 / 9)
    cv = {}
    for kname, win in N.WINS.items():
        tp = [(g, r) for g, _, r in test_preds]
        a, lo, hi, base = N.auprc_ci(tp, win)
        row.update({f"{kname}_auprc": a, f"{kname}_auprc_lo": lo, f"{kname}_auprc_hi": hi})
        cv[kname] = {"test": N.curves(tp, win), "val": N.curves(val_preds, win)}
        row[f"{kname}_event_ap"] = N.event_ap(cv[kname]["test"])
        row[f"{kname}_event_ap_val"] = N.event_ap(cv[kname]["val"])
        row[f"{kname}_event_ap_chunk"] = N.event_ap(cv[kname]["test"], "_chunk")
        c50 = cv[kname]["test"]
        ok = [(p, fa) for r, p, fa in zip(c50["recall"], c50["precision"], c50["fa_min"]) if r is not None and p is not None and r >= 0.5]
        row[f"{kname}_prec_at_r50"], row[f"{kname}_fa_at_r50"] = max(ok) if ok else (np.nan, np.nan)
    row["minutes"] = round((time.time() - t0) / 60, 2)
    for sub in ("curves", "preds"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    (OUT / "curves" / f"{name}.json").write_text(json.dumps({"alerts": [float(a) for a in N.ALERTS], **cv}))
    np.savez_compressed(OUT / "preds" / f"{name}_seed0.npz", games=np.array([g for g, _, _ in test_preds]),
                        subjects=np.array([s for _, s, _ in test_preds]),
                        **{f"score_{i}": -r for i, (_, _, r) in enumerate(test_preds)})
    np.savez_compressed(OUT / "preds" / f"{name}_val.npz", ids=np.array(val_ids, dtype=object).astype(str),
                        **{f"rate_{i}": r.astype(np.float32) for i, (_, r) in enumerate(val_preds)})
    return row


def main():
    mode, names = sys.argv[1], sys.argv[2].split(",")
    cfgs = {c["name"]: c for c in FU.configs()}
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / f"rows_{mode}.csv"
    for nm in names:
        c = cfgs[nm]
        recs = json.loads((FU.OUT / "hparams" / f"{nm}.json").read_text())
        chosen = [choose(r, c) for r in recs]
        if mode == "locked":
            _, modal = N.stability([list(h) if isinstance(h, tuple) else h for h in chosen])
            chosen = [modal] * len(chosen)
        row = refit(c, chosen, mode)
        old = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
        cols = list(dict.fromkeys(list(old.columns) + list(row)))
        pd.concat([old, pd.DataFrame([row])], ignore_index=True).reindex(columns=cols).to_csv(csv, index=False)
        print(f"{row['name']:<55} event AP {row['det_event_ap']:.3f} (val {row['det_event_ap_val']:.3f}) | ant {row['ant_event_ap']:.3f} | "
              f"P@R50 {row['det_prec_at_r50']:.2f}, FA/min {row['det_fa_at_r50']:.2f} | stability {row['stability']:.2f} {row['modal_setting']} | {row['minutes']}m", flush=True)


if __name__ == "__main__":
    main()
