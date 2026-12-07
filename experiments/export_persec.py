"""Rescore every model on the fMRI explorer page under the per-second rule and add the afternoon (2026-12-06) models.

    python -m experiments.export_persec VARIANT      # after export_fmri.py; VARIANT = the chosen aligned target, e.g. all_gauss
        -> results/dashboard/fmri_models.json, fmri_curves.json (rewritten in place)

Per-second rule (experiments/rule_perseconds.py): each second is a decision. Recall over events (>= 1 flagged second in
the event's window), precision over flagged seconds (inside any window), false positives per minute = flagged seconds
outside all windows / minutes. Windows: detection [t-2, t+5]; anticipation [t-3, t].
For every model whose test and validation predictions are on disk, the curve fields recall / precision / fa_min and the
model fields det_event_ap / det_event_ap_val / ant_event_ap / prec_at_r50 / fa_at_r50 are REPLACED by per-second values;
the alarm-rule values move to *_alarm fields. Models without stored predictions keep only their per-second fields from
the stored curves (recall_chunk = events with >= 1 flagged second, sec_precision) and get fa_min = null.
Added: the raw-pupil reruns (results/pupil_raw) and the aligned-target retrains (results/aligned/<variant>); the models
they replace are marked superseded_by. Output-shift models (ovn_*_d*) are marked retired (the shift is no longer used).
"""
import json
import sys

import numpy as np

from . import data as D
from . import export_overnight as EO
from . import fmri_nested as FN
from . import fusion as FU
from . import nested as N
from . import tgt_common as TC
from .export_dashboard import OUT, r3

R = D.REPO / "results"
WINS = {"det": (2, 5), "ant": (3, 0)}


def curves_ps(preds, win):
    Y = {}
    for g in D.GAMES:
        y = np.zeros(D.T[g], bool)
        for e in D.EVENTS[g]:
            y[max(0, e - win[0]): e + win[1] + 1] = True
        Y[g] = y
    mins = sum(len(r) for _, r in preds) / 60
    rec, prec, fa, srec = [], [], [], []
    for a in N.ALERTS:
        hit = n_ev = tp = fl = pos = 0
        for g, r in preds:
            on = r <= a
            y = Y[g][:len(on)]
            n_ev += len(D.EVENTS[g])
            hit += sum(bool(on[max(0, e - win[0]): e + win[1] + 1].any()) for e in D.EVENTS[g])
            tp += int((on & y).sum()); fl += int(on.sum()); pos += int(y.sum())
        rec.append(hit / n_ev); prec.append(tp / fl if fl else None); fa.append((fl - tp) / mins); srec.append(tp / pos)
    rd = lambda v: [None if x is None or not np.isfinite(x) else round(float(x), 5) for x in v]
    return dict(recall=rd(rec), precision=rd(prec), fa_min=rd(fa), sec_recall=rd(srec), sec_precision=rd(prec))


def ap_r50(c):
    cc = {"recall": c["recall"], "precision": c["precision"]}
    ok = [(p, f) for r, p, f in zip(c["recall"], c["precision"], c["fa_min"]) if r is not None and p is not None and f is not None and r >= 0.5]
    p50, f50 = max(ok) if ok else (None, None)
    return N.event_ap(cc), p50, f50


def load_any(d, name, shift=0):
    """(test, val) prediction lists [(game, alert rate)] from a results dir, or None."""
    t = d / "preds" / f"{name}_seed0.npz"
    v = d / "preds" / f"{name}_val.npz"
    if not t.exists():
        return None
    z = np.load(t)
    test = [(int(g), -z[f"score_{i}"]) for i, g in enumerate(z["games"])]
    val = None
    if v.exists():
        vv = np.load(v, allow_pickle=True)
        ids = vv["ids"]
        val = [(int(ids[i][1]), vv[f"rate_{i}"].astype(float)) for i in range(len(ids))]
    sh = (lambda P: [(g, np.r_[np.ones(shift), r[:-shift]]) for g, r in P]) if shift else (lambda P: P)
    return sh(test), (sh(val) if val is not None else None)


def where(cfg, row):
    """Results dir + stored name (+ shift) for a page config, or None."""
    for c, dd, nm, d, *_ in EO.OVERNIGHT:
        if c == cfg:
            return R / dd, nm, d
    if cfg == "timeonly":
        return R / "tgt", "clock2_hard-main__sel-main", 0
    src = row.get("source") if row else None
    cands = {"fmri": [FN.OUT], "fusion": [FU.OUT], "stable": [R / "stable"], "pupil (deployment-faithful)": [R / "nested_pupil2"],
             "pupil reference": [R / "nested", R / "preds"], "aligned": [], "pupil_raw": [R / "pupil_raw"]}.get(src, [])
    for d in cands + [R / "stable", FU.OUT, FN.OUT, R / "nested_pupil2", R / "nested"]:
        if (d / "preds" / f"{cfg}_seed0.npz").exists():
            return d, cfg, 0
    return None


def main(variant):
    M = json.loads((OUT / "fmri_models.json").read_text())
    C = json.loads((OUT / "fmri_curves.json").read_text())
    models, curves = M["rows"], C["rows"]
    events, weights = variant.split("_")

    # ---- new rows: raw-pupil reruns and aligned retrains
    lab = {"late_logreg_pupil+schaefer215_a0r6_gauss3": ("pupil + fMRI, two models mixed, 215 Schaefer parcels", "pupil + fMRI", False),
           "late_logreg_pupil+ho69_a0r6_gauss3": ("pupil + fMRI, two models mixed, 63 Harvard-Oxford regions", "pupil + fMRI", False),
           "pupil_logreg_pupil_a0r6_gauss3": ("pupil only (same 14 viewers)", "pupil (same 14 viewers)", False),
           "fmri_logreg_ho69_a0r6_gauss3": ("fMRI only, 63 Harvard-Oxford regions", "fMRI", False),
           "pupil_logreg_group_pupil_a0r6_gauss3": ("14-viewer average, pupil only", "group average: pupil (same 14 viewers)", True),
           "late_logreg_group_pupil+ho69_a0r6_gauss3": ("14-viewer average, pupil + fMRI, two models mixed, 63 Harvard-Oxford regions",
                                                        "group average: pupil + fMRI", True),
           "corrcagm_gm12": ("fMRI shared component (CorrCA K=1, 12 mm cubes)", "fMRI", False),
           "late_pupil+corrcagm_gm12": ("pupil + fMRI shared component, two models mixed", "pupil + fMRI", False)}
    ev_txt = "every play" if events == "all" else "big swings"
    new = []
    for v in ("all_gauss", "all_flat", "main_gauss", "main_flat"):
        d = R / "aligned" / v
        for base, (desc, fam, grp) in lab.items():
            nm = f"{base}__locked"
            if not (d / "preds" / f"{nm}_seed0.npz").exists():
                continue
            e_, w_ = v.split("_")
            cur = v == variant
            new.append(dict(config=f"al_{v}|{base}", label=f"Logistic regression · {desc} · trained on "
                            f"{'every play' if e_ == 'all' else 'big swings'}, aligned {w_} target · locked · raw pupil",
                            family=fam, model="logreg", latency_s=6, multi_viewer=grp, uses_video=False, stable=True,
                            protocol="v3 aligned target (2026-12-06 pm)", source="aligned", dir=str(d), name=nm,
                            superseded_by=None if cur else f"al_{variant}|{base}"))
    # older versions of these models are superseded by the chosen aligned variant
    repl = {"late_logreg_pupil+schaefer215_a0r6_gauss3__locked": "late_logreg_pupil+schaefer215_a0r6_gauss3",
            "late_logreg_pupil+ho69_a0r6_gauss3__locked": "late_logreg_pupil+ho69_a0r6_gauss3",
            "pupil_logreg_pupil_a0r6_gauss3__locked": "pupil_logreg_pupil_a0r6_gauss3",
            "fmri_logreg_ho69_a0r6_gauss3__locked": "fmri_logreg_ho69_a0r6_gauss3",
            "pupil_logreg_group_pupil_a0r6_gauss3__locked": "pupil_logreg_group_pupil_a0r6_gauss3",
            "late_logreg_group_pupil+ho69_a0r6_gauss3__locked": "late_logreg_group_pupil+ho69_a0r6_gauss3",
            "ovn_everyplay": "late_logreg_pupil+schaefer215_a0r6_gauss3", "ovn_corrca_fmri": "corrcagm_gm12",
            "ovn_corrca": "late_pupil+corrcagm_gm12", "ovn_combo": "late_pupil+corrcagm_gm12"}
    for m in models:
        if m["config"] in repl:
            m["superseded_by"] = f"al_{variant}|{repl[m['config']]}"
        if m["config"].startswith("ovn_") and m["config"][-3:-1] == "_d":
            m["superseded_by"] = "retired: output shift no longer used"
    models += new
    # grid 3 winners (results/grid3/best.json, big-swing test set): one row per distinct winning model
    bj = R / "grid3" / "best.json"
    if bj.exists():
        seen = set()
        for cat, b in sorted(json.loads(bj.read_text()).get("main", {}).items(), key=lambda kv: "unconstrained" in kv[0]):
            if not b or cat == "random" or "test_ap" not in b or "config" not in b:
                continue
            k_ = (b["config"], b["target"], b["family"], b["rule"])
            if k_ in seen:
                continue
            seen.add(k_)
            fam = {"pupil": "pupil (same 14 viewers)", "fmri": "fMRI", "late": "pupil + fMRI"}[b["family"]]
            models.append(dict(config=f"g3|{cat}", label=f"Grid 3 winner, {cat}" + (" (setting varies across folds)" if "unconstrained" in cat else "")
                               + f" · {' + '.join(q for q in b['config'].split('__') if b['family'] == 'late' or (b['family'] == 'pupil') == ('-pupil_' in q))} · {b['family']} · trained on {'every play' if b['target'].startswith('all') else 'big swings'}, "
                               f"{b['target'].split('_')[1]} target · rule {b['rule']}", family=fam, model=b["config"].split("-")[0],
                               latency_s=6, multi_viewer=False, uses_video=False, stable="unconstrained" not in cat,
                               protocol="v4 grid 3 (6 Dec pm)", source="grid3", g3=dict(cfg=b["config"], target=b["target"], fam=b["family"], rule=b["rule"]),
                               superseded_by=None))

    # ---- per-second curves + model fields
    keep = {(c["config"], c["scoring"], c["split"]): c for c in curves}
    out_curves = []
    rows_by = {m["config"]: m for m in models}
    ref = None
    for cfg in list(dict.fromkeys([m["config"] for m in models] + ["random", "timeonly"])):
        m = rows_by.get(cfg, {})
        if m.get("source") == "grid3":
            P = load_g3(**m["g3"])
        else:
            loc = (Path_(m["dir"]), m["name"], 0) if m.get("source") == "aligned" else where(cfg, m)
            P = load_any(*loc) if loc else None
        if cfg == "random":
            ref = ref or load_any(R / "pupil_raw", "pupil_logreg_pupil_a0r6_gauss3__locked")[0]
            P = tuple([(g, np.random.default_rng(100 + i).uniform(size=len(r))) for i, (g, r) in enumerate(ref)] for _ in range(2))
        for sc, win in WINS.items():
            for split in ("test", "val"):
                old = keep.get((cfg, sc, split))
                if P is not None and P[0 if split == "test" else 1] is not None:
                    c = curves_ps(P[0 if split == "test" else 1], win)
                    row = dict(key=f"{cfg}|{sc}|{split}", config=cfg, source=m.get("source", "reference"), scoring=sc, split=split,
                               **{k: json.dumps(v) for k, v in c.items()})
                    if old:
                        row.update({f"{k}_alarm": old[k] for k in ("recall", "precision", "fa_min") if k in old})
                elif old and "recall_chunk" in old:
                    rc, sp = json.loads(old["recall_chunk"]), json.loads(old["sec_precision"])
                    c = dict(recall=rc, precision=sp, fa_min=[None] * len(rc))
                    row = dict(old, recall=json.dumps(rc), precision=json.dumps(sp), fa_min=json.dumps(c["fa_min"]),
                               recall_alarm=old["recall"], precision_alarm=old["precision"], fa_min_alarm=old["fa_min"])
                else:
                    if m and not m.get("superseded_by"):
                        m["superseded_by"] = "archived: no per-second curves stored (round-1 pupil, old protocol)"
                    continue
                for k in [k for k in row if k.endswith("_onset") or k.endswith("_chunk")]:
                    row.pop(k)
                out_curves.append(row)
                if m:
                    ap, p50, f50 = ap_r50(c)
                    pre = "det" if sc == "det" else "ant"
                    if split == "test":
                        m.setdefault(f"{pre}_event_ap_alarm", m.get(f"{pre}_event_ap"))
                        m[f"{pre}_event_ap"] = r3(ap)
                        if sc == "det":
                            m.setdefault("prec_at_r50_alarm", m.get("prec_at_r50")); m.setdefault("fa_at_r50_alarm", m.get("fa_at_r50"))
                            m["prec_at_r50"], m["fa_at_r50"] = r3(p50) if p50 is not None else None, r3(f50) if f50 is not None else None
                    else:
                        m.setdefault(f"{pre}_event_ap_val_alarm", m.get(f"{pre}_event_ap_val"))
                        m[f"{pre}_event_ap_val"] = r3(ap)
        print(f"{cfg[:70]:<70} {m.get('det_event_ap')} (val {m.get('det_event_ap_val')}){'' if P else '  [from stored curves]'}", flush=True)
    for m in models:
        m.pop("det_event_ap_chunk", None)
        m.pop("dir", None); m.pop("name", None); m.pop("g3", None)
    M["rows"], C["rows"] = models, out_curves
    note = ("Rescored 2026-12-06 pm under the per-second rule (experiments/export_persec.py); alarm-rule values in *_alarm fields.")
    M["meta"].append({"label": "Scoring", "value": note}); C["meta"].append({"label": "Scoring", "value": note})
    clean = lambda rows: [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()} for r in rows]
    (OUT / "fmri_models.json").write_text(json.dumps({"rows": clean(models), "meta": M["meta"]}, separators=(",", ":")))
    (OUT / "fmri_curves.json").write_text(json.dumps({"rows": clean(out_curves), "meta": C["meta"]}, separators=(",", ":")))
    print("models", len(models), "curves", len(out_curves))


def load_g3(cfg, target, fam, rule, ev="main"):
    """(test, val) prediction lists from a grid3 preds file (alert rates per viewer x game; val keyed fold_game)."""
    z = np.load(R / "grid3" / target / "preds" / f"{cfg}.npz")
    test, val = [], []
    for k in z.files:
        parts = k.split("|")
        if parts[1:4] != [fam, ev, rule]:
            continue
        A = z[k].astype(float)
        if parts[0] == "test":
            test += [(int(parts[4]), A[i]) for i in range(A.shape[0])]
        elif parts[0] == "val":
            val += [(int(parts[4].split("_")[1]), A[i]) for i in range(A.shape[0])]
    return sorted(test, key=lambda x: x[0]), val


def Path_(s):
    from pathlib import Path
    return Path(s)


if __name__ == "__main__":
    main(sys.argv[1])
