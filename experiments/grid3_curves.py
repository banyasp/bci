"""Precision-recall curves for EVERY grid3 model (per-second rule), for the frontier explorer and the report's frontier charts.

    python -m experiments.grid3_curves      # -> results/library/curves.json (explorer), results/grid3/frontier_panels.csv (report)

One curve per (config, training target, family, test set, rule, split): recall (events with >= 1 flagged second in
[t-2, t+5]) and precision (flagged seconds inside any window) at the 60 alert rates of nested.ALERTS, from the stored
test and validation alert rates (results/grid3/<target>/preds/<config>.npz). Metadata parsed from the config name:
architecture, pupil window, fMRI input, fMRI window, k. Competitors: time only (the clock configs, same harness) and
random flags (iid uniform, 5 seeds averaged).
frontier_panels.csv: for each test set x training events, the Pareto frontier (over test curves of every nested model,
both weightings, both rules) of each family, plus the overall frontier, with the owning model of every point.
"""
import glob
import json
import re

import numpy as np
import pandas as pd

from . import data as D
from . import grid3 as G
from . import nested as N

R = D.REPO / "results" / "grid3"


def meta(cfg):
    parts = cfg.split("__")
    out = dict(arch=parts[0].split("-")[0], pupil_window="", fmri_input="", fmri_window="")
    for p in parts:
        body = p.split("-", 1)[1]
        m = re.search(r"_a(\d+)r(\d+)$", body)
        win = f"{'-' + m.group(1) if m.group(1) != '0' else '0'}..+{m.group(2)} s" if m else ""
        if body.startswith("pupil_"):
            out["pupil_window"] = win
        elif body.startswith("clock"):
            out["fmri_input"] = "time only (t, t/T)"
        else:
            name = re.sub(r"_a\d+r\d+$", "", body)
            name = (name.replace("corrca_gm12_K1-2-3-5", "shared components (CorrCA, K chosen)").replace("schaefer215", "Schaefer 215")
                    .replace("ho69", "Harvard-Oxford 63").replace("yeo17", "Yeo 17").replace("yeo7", "Yeo 7").replace("hyp6", "6 ROIs"))
            name = re.sub(r"top_(.+?)_k([\d-]+)", lambda mm: f"top-k {mm.group(1)}, k = {mm.group(2).replace('-', '/')}", name)
            out["fmri_input"], out["fmri_window"] = name, win
    return out


def curve(Rd, ev):
    c = G.curves(Rd, ev)
    rd = lambda v: [None if x is None or not np.isfinite(x) else round(float(x), 4) for x in v]
    return rd(c["recall"]), rd(c["precision"]), rd(c["fp_per_min"])


def pareto(points):
    """points: [(recall, precision, owner)] -> frontier sorted by recall."""
    pts = sorted([p for p in points if p[0] is not None and p[1] is not None], key=lambda p: (-p[0], -p[1]))
    out, best = [], -1
    for p in pts:
        if p[1] > best + 1e-12:
            out.append(p); best = p[1]
    return sorted(out)


def main():
    rows = []
    for f in sorted(glob.glob(str(R / "*_*" / "*.json"))):
        if "/final/" in f:
            continue
        d = json.load(open(f))
        z = np.load(R / d["target"] / "preds" / f"{d['config']}.npz")
        keys = z.files
        mt = meta(d["config"])
        for r in d["rows"]:
            fam, ev, rule = r["family"], r["eval"], r["rule"]
            E = G.EVAL[ev]
            for split in ("test", "val"):
                pre = f"{split}|{fam}|{ev}|{rule}|"
                ks = [k for k in keys if k.startswith(pre)]
                if not ks:
                    continue
                Rd = {k.split("|")[-1]: z[k].astype(float) for k in ks}
                Ev = {k: E[int(k.split("_")[-1])] for k in Rd}
                rec, prec, fp = curve(Rd, Ev)
                rows.append(dict(key=f"{d['config']}|{d['target']}|{fam}|{ev}|{rule}|{split}", config=d["config"], target=d["target"],
                                 train_events="every play" if d["target"].startswith("all") else "big swings",
                                 weights="Gaussian" if d["target"].endswith("gauss") else "flat", family=fam, eval=ev, rule=rule,
                                 split=split, is_clock="clock" in d["config"], stability=r["stability"],
                                 test_ap=r["test_ap"], val_ap=r["val_ap"], **mt,
                                 recall=json.dumps(rec), precision=json.dumps(prec), fp_per_min=json.dumps(fp)))
        print(f["config"] if False else d["config"], d["target"], flush=True)
    # random flags
    for ev in ("main", "all"):
        cs = [curve({g: np.random.default_rng(100 + s).uniform(size=(14, D.T[g])) for g in D.GAMES}, G.EVAL[ev]) for s in range(5)]
        avg = lambda i: [round(float(np.mean([c[i][j] for c in cs if c[i][j] is not None])), 4) for j in range(len(N.ALERTS))]
        for split in ("test", "val"):
            rows.append(dict(key=f"random|{ev}|{split}", config="random flags", target="", train_events="", weights="", family="random",
                             eval=ev, rule="", split=split, is_clock=False, stability=None, test_ap=None, val_ap=None, arch="", pupil_window="",
                             fmri_input="", fmri_window="", recall=json.dumps(avg(0)), precision=json.dumps(avg(1)), fp_per_min=json.dumps(avg(2))))
    (D.REPO / "results/library").mkdir(parents=True, exist_ok=True)
    (D.REPO / "results/library/curves.json").write_text(json.dumps({"rows": rows, "meta": [
        {"label": "grid3_curves.py", "value": (D.REPO / "experiments/grid3_curves.py").read_text(), "type": "code", "lang": "python"},
        {"label": "Input", "value": "results/grid3/<target>/preds/<config>.npz (test and validation alert rates of every grid3 model)"}]},
        separators=(",", ":"), default=float))
    print("curves", len(rows))
    # report panels: Pareto frontier per family and overall, test curves, nested rules (1se, best), both weightings
    df = pd.DataFrame(rows)
    nested = df[(df.split == "test") & df.rule.isin(["1se", "best"]) & ~df.is_clock & (df.family != "random")]
    out = []
    for ev in ("main", "all"):
        for te in ("big swings", "every play"):
            sl = nested[(nested["eval"] == ev) & (nested.train_events == te)]
            groups = {"pupil only": sl[sl.family == "pupil"], "fMRI only": sl[sl.family == "fmri"], "pupil + fMRI": sl[sl.family == "late"], "all models": sl}
            for gname, g in groups.items():
                pts = []
                for _, r in g.iterrows():
                    own = f"{r.config} · {r.weights} · {r.rule}"
                    pts += [(a, b, own) for a, b in zip(json.loads(r.recall), json.loads(r.precision))]
                for rr, pp, own in pareto(pts):
                    out.append(dict(test_set="40 big swings" if ev == "main" else "all 260 plays", trained_on=te, series=gname,
                                    recall=rr, precision=pp, owner=own))
            for ref, sel in (("time only", df[(df.split == "test") & df.is_clock & (df["eval"] == ev) & (df.train_events == te) &
                                               (df.weights == "Gaussian") & (df.rule == "1se")]),
                             ("random flags", df[(df.split == "test") & (df.family == "random") & (df["eval"] == ev)])):
                if len(sel):
                    r = sel.iloc[0]
                    for a, b in zip(json.loads(r.recall), json.loads(r.precision)):
                        if a is not None and b is not None:
                            out.append(dict(test_set="40 big swings" if ev == "main" else "all 260 plays", trained_on=te, series=ref,
                                            recall=a, precision=b, owner=ref))
    pd.DataFrame(out).to_csv(R / "frontier_panels.csv", index=False)
    print("panel rows", len(out))


if __name__ == "__main__":
    main()
