"""Representation study: nested-CV harness for "how should one viewer's brain data be represented?"

Every representation is a transform that may be LEARNED; it is fitted only on the training games of the fold in which
it is used (each inner 6-game training set for validation predictions, the outer 8-game training set for the test
game). On top of it: a weighted logistic regression (experiments/wmodels.WLinear, standardised inputs), Gaussian +-3 s
targets (side "both"), nested.inner_pairs inner validation, hyperparameters (representation x C) chosen with
nested.select_hp(rule="1se") from candidates ordered simplest -> most complex, alert-rate thresholds (nested.rate_fn),
per-event curves (nested.curves) and event AP (nested.event_ap). The plain "best" rule is reported alongside.

Each run also caches, per outer fold, the chosen candidate's inner-training / validation / test scores so that
late fusion with the pupil (rep_fuse.py) can reuse them without refitting.

Representation interface:
    rep.hps                      candidates for the representation (simplest first), e.g. numbers of components
    rep.fit(train_games)         -> state, learned on those games only (all 14 viewers' data in them)
    rep.features(state, hp, g)   -> (14, T_g, D) per-anchor inputs for every viewer of game g
    rep.weights(g) (optional)    -> (14, T_g) multiplicative training weights (e.g. DVARS down-weighting)
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")

import json
import pickle
import time

import numpy as np
import pandas as pd

from . import data as D
from . import fmri_data as F
from . import nested as N
from . import windowed as W
from . import wmodels as WM

OUT = D.REPO / "results" / "rep" / (D.EVENT_TAG.strip("_") or ".")   # secondary targets: results/rep/ge05/
SUBJ = list(F.SUBJECTS)
NS = len(SUBJ)
TGT = {g: W.targets(g, side="both", **N.TARGET) for g in D.GAMES}
C_DEF = (1e-5, 1e-4, 1e-3, 1e-2)


def window(x, p_a, p_r):
    """x: (..., T, R) -> (..., T, R * (p_a + 1 + p_r)), anchor T sees seconds T - p_a .. T + p_r (edge-padded)."""
    T = x.shape[-2]
    idx = np.clip(np.arange(T)[:, None] + np.arange(-p_a, p_r + 1)[None, :], 0, T - 1)
    y = x[..., idx, :]                                         # (..., T, L, R)
    return y.reshape(*x.shape[:-2], T, -1).astype(np.float32)


_CACHE = {}


GM_DIR = "/private/tmp/claude-501/s/688868174901/scratchpad/rep_gm"   # derived voxel arrays (large; not in results)


def atlas(name):
    """{game: (14, T, R)}. 'gm12' / 'gm6': grey-matter voxels (rep_gm.py), block-averaged to 12 mm or the 6 mm
    voxels valid in all 14 viewers."""
    if name not in _CACHE:
        if name == "gm12nocb":                                 # gm12 without cerebellar cubes (z < -25 and y < -40 mm)
            xyz = np.load(f"{GM_DIR}/gm12_coords.npy")
            keep = ~((xyz[:, 2] < -25) & (xyz[:, 1] < -40))
            _CACHE[name] = {g: x[:, :, keep] for g, x in atlas("gm12").items()}
        elif name.startswith("gm"):
            _CACHE[name] = {g: np.load(f"{GM_DIR}/{name}_game{g}.npy") for g in D.GAMES}
        else:
            _CACHE[name] = F.load(name)
    return _CACHE[name]


# ------------------------------------------------------------------ models on top of the representation
class LogReg:
    """Weighted logistic regression (WLinear) with one C."""
    def __init__(self, C):
        self.C = C

    def fit(self, X, y, w, aux=None):
        self.m = WM.WLinear("logreg", C_grid=(self.C,)).fit(X, y, w, X[:50], y[:50])
        return self

    def score(self, X):
        return self.m.score(X)


# ------------------------------------------------------------------ metrics
def at_recall(c, r0=0.5):
    """precision and false alarms / min at the first alert rate whose recall reaches r0 (main alarm rule)."""
    for r, p, f in zip(c["recall"], c["precision"], c["fa_min"]):
        if r is not None and r >= r0:
            return p, f
    return None, None


def summarize(test_preds, val_preds):
    row, cv = {}, {}
    for k, win in N.WINS.items():
        tp = [(g, r) for g, _, r in test_preds]
        a, lo, hi, base = N.auprc_ci(tp, win)
        row.update({f"{k}_auprc": a, f"{k}_auprc_lo": lo, f"{k}_auprc_hi": hi})
        cv[k] = {"test": N.curves(tp, win), "val": N.curves(val_preds, win)}
        row[f"{k}_event_ap"] = N.event_ap(cv[k]["test"])
        row[f"{k}_event_ap_val"] = N.event_ap(cv[k]["val"])
        row[f"{k}_event_ap_chunk"] = N.event_ap(cv[k]["test"], "_chunk")
        row[f"{k}_event_ap_val_chunk"] = N.event_ap(cv[k]["val"], "_chunk")
    row["prec_at_r50"], row["fa_min_at_r50"] = at_recall(cv["det"]["test"])
    row["prec_at_r50_val"], row["fa_min_at_r50_val"] = at_recall(cv["det"]["val"])
    return row, cv


def save(name, row, cv, records, test_preds, val_preds, val_ids):
    for sub in ("hparams", "curves", "preds"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    (OUT / "hparams" / f"{name}.json").write_text(json.dumps(records, indent=1, default=str))
    (OUT / "curves" / f"{name}.json").write_text(json.dumps({"alerts": [float(a) for a in N.ALERTS], **cv}))
    np.savez_compressed(OUT / "preds" / f"{name}_seed0.npz", games=np.array([g for g, _, _ in test_preds]),
                        subjects=np.array([s for _, s, _ in test_preds]),
                        **{f"score_{i}": -r for i, (_, _, r) in enumerate(test_preds)})
    np.savez_compressed(OUT / "preds" / f"{name}_val.npz", ids=np.array(val_ids, dtype=object).astype(str),
                        **{f"rate_{i}": r.astype(np.float32) for i, (_, r) in enumerate(val_preds)})
    import fcntl
    csv = OUT / "rows.csv"
    with open(OUT / ".rows.lock", "w") as lk:                  # two worker processes may finish together
        fcntl.flock(lk, fcntl.LOCK_EX)
        df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
        if len(df) and "name" in df:
            df = df[df.name != name]
        pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(csv, index=False)
        fcntl.flock(lk, fcntl.LOCK_UN)


# ------------------------------------------------------------------ the nested loop
def run(rep, name, Cs=C_DEF, model=LogReg, rules=("1se", "best"), desc="", extra=None):
    """Nested leave-one-game-out for representation `rep`. Writes rows / curves / preds / hparams for each rule
    (name for 1se, name + '__best' for the best rule if it differs) and a fusion cache (results/rep/cache/)."""
    t0 = time.time()
    order = [(h, C) for h in rep.hps for C in Cs]
    key = lambda h: json.dumps(h, default=str)
    wfun = getattr(rep, "weights", None)

    def stack(state, hp, games):
        Xs, y, w = [], [], []
        for g in games:
            f = rep.features(state, hp, g)                     # (14, T, D)
            Xs.append(f.reshape(-1, f.shape[-1]))
            y.append(np.tile(TGT[g][0], NS))
            ww = np.tile(TGT[g][1], NS)
            if wfun is not None:
                ww = ww * wfun(g).reshape(-1)
            w.append(ww)
        return np.concatenate(Xs), np.concatenate(y), np.concatenate(w)

    def per_seq(scores, games):
        out, i = {}, 0
        for g in games:
            for s in SUBJ:
                out[g, s] = scores[i: i + D.T[g]]
                i += D.T[g]
        return out

    res = {r: dict(test=[], val=[], ids=[], records=[], cache=[]) for r in rules}
    for test_g in D.GAMES:
        rest = [g for g in D.GAMES if g != test_g]
        pairs = N.inner_pairs(rest)
        scores = {key(c): [] for c in order}
        inner = []
        for pair in pairs:
            trg = [g for g in rest if g not in pair]
            st = rep.fit(trg)
            out = {}
            for hp in rep.hps:
                Xtr, ytr, wtr = stack(st, hp, trg)
                Xva, yva, _ = stack(st, hp, list(pair))
                wb = W.balance(ytr, wtr)
                for C in Cs:
                    m = model(C).fit(Xtr, ytr, wb, aux=dict(state=st, hp=hp, games=trg, rep=rep))
                    sva = m.score(Xva)
                    scores[key((hp, C))].append(WM._auprc(yva, sva))
                    out[key((hp, C))] = (m.score(Xtr).astype(np.float32), per_seq(sva, list(pair)))
            inner.append((pair, out))
        rec_base = dict(test_game=test_g, inner_pairs=[list(p) for p in pairs], candidates=[key(c) for c in order],
                        inner_scores=scores, inner_mean={k: float(np.mean(v)) for k, v in scores.items()})
        chosen_by = {}
        for rule in rules:
            ch, info = N.select_hp(scores, [key(c) for c in order], rule=rule)
            chosen_by[rule] = ch
            res[rule]["records"].append(dict(rec_base, rule=rule, chosen=ch, **{k: v for k, v in info.items()
                                                                                  if k != "best"}, best=info["best"]))
        # refit the representation on all 8 training games, then each distinct chosen candidate
        st = rep.fit(rest)
        fitted = {}
        for ch in set(chosen_by.values()):
            hp, C = json.loads(ch)
            hp = rep.hps[[key(h) for h in rep.hps].index(key(hp))]
            Xtr, ytr, wtr = stack(st, hp, rest)
            Xte, _, _ = stack(st, hp, [test_g])
            m = model(C).fit(Xtr, ytr, W.balance(ytr, wtr), aux=dict(state=st, hp=hp, games=rest, rep=rep))
            ref = m.score(Xtr).astype(np.float32)          # row-aligned (fusion needs it)
            fitted[ch] = (ref, per_seq(m.score(Xte), [test_g]))
        for rule in rules:
            ch = chosen_by[rule]
            R = res[rule]
            fold_cache = dict(test_game=test_g, chosen=ch, inner=[], test=fitted[ch])
            for pair, out in inner:
                ref, val = out[ch]
                rf = N.rate_fn(ref)
                for (g, s), sc in val.items():
                    R["val"].append((g, rf(sc)))
                    R["ids"].append((test_g, g, s))
                fold_cache["inner"].append(dict(pair=list(pair), ref=ref, val=val))
            ref, te = fitted[ch]
            rf = N.rate_fn(ref)
            R["test"] += [(g, s, rf(sc)) for (g, s), sc in te.items()]
            R["cache"].append(fold_cache)
        print(f"  [{name}] fold {test_g}: 1se {chosen_by.get('1se')} best {chosen_by.get('best')} "
              f"({(time.time() - t0) / 60:.1f} m)", flush=True)

    rows = {}
    for rule in rules:
        R = res[rule]
        chosen = [r["chosen"] for r in R["records"]]
        share, mode = N.stability([json.loads(c) for c in chosen])
        nm = name if rule == "1se" else f"{name}__{rule}"
        row = dict(name=nm, base=name, rule=rule, desc=desc, dims=None, chosen=json.dumps(chosen),
                   stability=share, stable=share >= 8 / 9 - 1e-9, mode=json.dumps(mode),
                   minutes=round((time.time() - t0) / 60, 2), **(extra or {}))
        r2, cv = summarize(R["test"], R["val"])
        row.update(r2)
        save(nm, row, cv, R["records"], R["test"], R["val"], R["ids"])
        (OUT / "cache").mkdir(parents=True, exist_ok=True)
        with open(OUT / "cache" / f"{nm}.pkl", "wb") as f:
            pickle.dump(R["cache"], f)
        rows[rule] = row
        print(f"{nm:<44} test {row['det_event_ap']:.3f} val {row['det_event_ap_val']:.3f} | ant {row['ant_event_ap']:.3f}"
              f" | P@R50 {row['prec_at_r50']} FA/min {row['fa_min_at_r50']} | chunk {row['det_event_ap_chunk']:.3f} | "
              f"stab {share:.2f} mode {mode} | {row['minutes']} m", flush=True)
    return rows
