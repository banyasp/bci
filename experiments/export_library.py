"""Data files for the model library page (claude.ai artifact "E590 BCI model library").

    python -m experiments.export_library      # after grid3_summary and grid3_final -> results/library/*.json

catalog.json   one row per input block and per architecture: shape, formula, hyperparameter grid (from grid3.ARCH)
grid.json      every grid3 row (config x training target x family x test set x rule): val / test AP, stability
winners.json   the best model per category and test set (chosen on validation), with its final fit's weights,
               activation patterns, per-network summary and stability (results/grid3/final)
boundary.json  the late winner's in-sample (pupil percentile, fMRI percentile, label) points and alpha
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import grid3 as G

OUT = D.REPO / "results" / "library"
SRC = D.REPO / "results" / "grid3"


def dump(name, rows, inputs, code_files):
    meta = [{"label": f, "value": (D.REPO / "experiments" / f).read_text(), "type": "code", "lang": "python"} for f in code_files]
    meta.append({"label": "Input", "value": inputs})
    clean = lambda v: None if isinstance(v, float) and not np.isfinite(v) else v
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, separators=(",", ":"), default=float))
    print(name, len(rows), (OUT / f"{name}.json").stat().st_size // 1024, "KB")


def catalog():
    rows = []
    add = lambda **k: rows.append(k)
    add(id="in_pupil", kind="input", name="Pupil", dims="1 + 3 × (p_a + 1 + p_r)", example="16 for 0…+4 s; 22 for −2…+4 s",
        what="Pupil level at τ relative to the previous 30 s (mean of second τ minus the 30 s mean, divided by its SD), plus peak − first sample, "
             "slope and area − first sample of each 1 s chunk from τ − p_a to τ + p_r. Raw pupil (no luminance regression), 20 Hz, z-scored per viewer.",
        windows="0…+4, −2…+2, −2…+4, −4…+4, −2…+6, 0…+6 s", sites="eye tracker")
    for at, n, d in (("hyp6", 6, "6 hypothesis regions: V1, vmPFC, precuneus, hippocampus, NAcc, VTA"),
                     ("yeo7", 7, "7 large-scale networks (Yeo 2011)"), ("yeo17", 17, "17 networks (Yeo 2011)"),
                     ("ho69", 63, "63 Harvard-Oxford regions (non-regions removed)"),
                     ("schaefer215", 215, "Schaefer 200 cortical parcels (7-network labels) + 15 subcortical")):
        add(id=f"in_{at}", kind="input", name=f"fMRI · {d.split(':')[0].split('(')[0].strip()}", dims=f"{n} × (p_a + 1 + p_r)",
            example=f"{n * 7} for 0…+6 s", what=f"{d}. Each region's mean BOLD signal (z-scored per run, white matter and CSF regressed) "
            f"at seconds τ − p_a … τ + p_r.", windows="0…+6 s (also 0…+4, 0…+8, −2…+6 for HO and Schaefer)", sites=f"{n} regions")
    add(id="in_corrca", kind="input", name="fMRI · shared components (CorrCA)", dims="K × (p_a + 1 + p_r)", example="7 for K = 1, 0…+6 s",
        what="938 grey-matter cubes (12 mm). On the training games only, find spatial filters v that maximise between-viewer over "
             "within-viewer covariance (R_b v = ρ R_w v, 5% shrinkage); project each viewer on the top K. Label-free.",
        windows="0…+6 s; K ∈ {1, 2, 3, 5} chosen on validation", sites="whole grey matter")
    add(id="in_topk", kind="input", name="fMRI · top-k regions (lightweight)", dims="k × (p_a + 1 + p_r)", example="35 for k = 5, 0…+6 s",
        what="Inside each training set: rank regions by max over the window's seconds of |weighted correlation(region at τ + l, y(τ))|; keep the "
             "top k. Fewer measurement sites. k chosen on validation.", windows="0…+6 s; k ∈ {3, 5, 10, 20} (Schaefer), {3, 5, 10} (HO)",
        sites="k regions")
    add(id="in_clock", kind="input", name="Time only (competitor)", dims="2", example="2",
        what="[t, t / T]: seconds into the clip and the share of the clip elapsed. Not a brain model; the baseline to beat.", windows="—", sites="none")
    for arch, (hpn, grids) in G.ARCH.items():
        info = {"logreg": ("Logistic regression (L2)", "s(x) = b + wᵀz", "Σᵢ wᵢ·log(1 + e^(−yᵢ s(xᵢ))) + ‖w‖² / (2C), y ∈ {−1, +1}",
                           "a hyperplane wᵀz = θ' in the standardized input space", "sklearn LogisticRegression (lbfgs)"),
                "svm_lin": ("Linear SVM", "s(x) = b + wᵀz", "C · Σᵢ wᵢ·max(0, 1 − yᵢ s(xᵢ))² + ½‖w‖²",
                            "a hyperplane", "sklearn LinearSVC (squared hinge)"),
                "svm_rbf": ("RBF-kernel SVM (Nyström)", "s(x) = b + vᵀφ(z), φ = 300 Nyström features of k(z, z') = exp(−‖z − z'‖² / D)",
                            "linear SVM loss on φ(z)", "curved: a level set of a sum of Gaussian bumps", "sklearn Nystroem + LinearSVC"),
                "mlp": ("Small neural network (MLP)", "s(x) = w₂ᵀ ReLU(W₁z + b₁) + b₂, 16 hidden units",
                        "Σᵢ wᵢ·BCE(s(xᵢ), yᵢ) / Σᵢ wᵢ + weight decay ‖W‖², Adam, 30 epochs", "piecewise flat: flat pieces joined at creases",
                        "PyTorch (experiments/wmodels.WMLP)")}[arch]
        add(id=f"arch_{arch}", kind="architecture", name=info[0], score=info[1], loss=info[2], boundary=info[3], impl=info[4],
            hp=hpn, grid_pupil=", ".join(f"{x:g}" for x in grids["p"]), grid_fmri=", ".join(f"{x:g}" for x in grids["f"]),
            note="z = standardized input (minus training mean, divided by training SD); wᵢ = sample weight (Gaussian or flat target, "
                 "classes rebalanced). Hyperparameter chosen per fold on validation with the 1-SE rule, simplest first.")
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dump("catalog", catalog(), "experiments/grid3.py ARCH; descriptions written by hand", ["grid3.py"])
    rows = []
    for f in glob.glob(str(SRC / "*" / "*.json")):
        if Path(f).parent.name == "final" or f.endswith("best.json"):
            continue
        d = json.load(open(f))
        for r in d["rows"]:
            rows.append(dict(key=f"{r['config']}|{r['target']}|{r['family']}|{r['eval']}|{r['rule']}", config=r["config"],
                             target=r["target"], family=r["family"], eval=r["eval"], rule=r["rule"], val_ap=r["val_ap"],
                             test_ap=r["test_ap"], prec_r50=r["test_prec_r50"], fp_r50=r["test_fp_per_min_r50"],
                             stability=r["stability"], modal=json.dumps(r["modal"])))
    dump("grid", rows, "results/grid3/<target>/<config>.json (experiments/grid3.py)", ["grid3.py", "grid3_plan.py"])
    best = json.loads((SRC / "best.json").read_text())
    win, bnd, bq = [], [], []
    for ev in ("main", "all"):
        for cat, b in best.get(ev, {}).items():
            if b is None:
                continue
            f = SRC / "final" / f"{ev}_{cat}.json"
            fin = json.loads(f.read_text()) if f.exists() else {}
            row = dict(key=f"{ev}|{cat}", eval=ev, category=cat, **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in b.items()})
            for slot, m in fin.get("members", {}).items():
                row[f"{slot}_name"] = m["name"]; row[f"{slot}_C"] = m["C"]; row[f"{slot}_dims"] = m["dims"]
                row[f"{slot}_stab_min"] = min(m["stability"]); row[f"{slot}_layout"] = json.dumps(m["layout"])
            if "alpha" in fin:
                row["alpha"] = fin["alpha"]
            win.append(row)
            if "boundary" in fin and cat == "pupil + fMRI":
                for p in fin["boundary"]["points"]:
                    bnd.append(dict(eval=ev, pupil_pct=p[0], fmri_pct=p[1], label=["neither", "other play", "big swing"][p[2]]))
                for k, H in enumerate(fin["boundary"]["hist"]):
                    for i, row in enumerate(H):
                        for j, cnt in enumerate(row):
                            if cnt:
                                bq.append(dict(eval=ev, label=["neither", "other play", "big swing"][k], i=i, j=j, count=cnt,
                                               alpha=fin["boundary"]["alpha"]))
    dump("winners", win, "results/grid3/best.json, results/grid3/final/*.json (experiments/grid3_summary.py, grid3_final.py)",
         ["grid3_summary.py", "grid3_final.py"])
    dump("boundary_h", bq, "40 x 40 histogram of (pupil percentile, fMRI percentile) over ALL viewer-seconds, per label, final fit "
         "(cell i, j = [i/40, (i+1)/40) x [j/40, (j+1)/40))",
         ["grid3_final.py"])
    dump("boundary", bnd, "results/grid3/final/<eval>_pupil + fMRI.json (in-sample percentiles of the final fit)", ["grid3_final.py"])


if __name__ == "__main__":
    main()
