"""Health check for the running grid (run every ~20 min while it works).

    python -m experiments.grid3_audit      # prints a compact report; exit code 1 if anything needs attention

Checks: grid processes alive and logs advancing; Tracebacks / errors in run_*.log; every results/grid3/<target>/*.json
parses, has the expected rows (families x 2 test sets x 4 rules, or 2 rules for files from before the 'best' rule),
no NaN APs; red flags: a brain model's test AP at or below random flags on its test set, |val - test| > 0.10 on the
big-swing set, predictions that are constant (one value) in a saved preds file; free disk and memory.
"""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

from . import data as D

R = D.REPO / "results" / "grid3"
RANDOM = {"main": 0.091, "all": 0.483}


def main():
    issues, notes = [], []
    ps = subprocess.run(["pgrep", "-fl", "experiments.grid3 "], capture_output=True, text=True).stdout.strip().splitlines()
    lanes = subprocess.run(["pgrep", "-fl", "run_lane"], capture_output=True, text=True).stdout.strip().splitlines()
    notes.append(f"grid processes: {len(ps)} {[p.split('grid3 ')[-1] for p in ps]}; lane scripts: {len(lanes)}")
    now = time.time()
    for f in sorted(glob.glob(str(R / "run_*.log"))):
        txt = open(f, errors="ignore").read()
        name = os.path.basename(f)
        age = (now - os.path.getmtime(f)) / 60
        done = "DONE" in txt.splitlines()[-1] if txt.strip() else False
        live = txt.split("STOPPED (")[-1]           # text after the last restart marker: earlier, fixed crashes don't count
        if "Traceback" in live or "PHASE" in live and "FAILED" in live:
            issues.append(f"{name}: Traceback present")
        for bad in ("MemoryError", "Killed", "nan", "ConvergenceWarning"):
            if bad in txt and bad != "nan":
                (issues if bad in ("MemoryError", "Killed") else notes).append(f"{name}: contains {bad}")
        notes.append(f"{name}: last write {age:.0f} min ago{' (phase done)' if done else ''}")
        running = any(name.replace("run_", "").replace(".log", "") == p.split("grid3 ")[-1].split()[0] for p in ps)
        if running and age > 25:
            issues.append(f"{name}: its job is running but the log has not moved for {age:.0f} min")
    n_files = 0
    for f in sorted(glob.glob(str(R / "*_*" / "*.json"))):
        if "/final/" in f:
            continue
        n_files += 1
        try:
            d = json.load(open(f))
        except Exception as e:
            issues.append(f"{f}: does not parse ({e})"); continue
        rows = d.get("rows", [])
        fams = {r["family"] for r in rows}
        rules = {r["rule"] for r in rows}
        exp = len(fams) * 2 * len(rules)
        if len(rows) != exp:
            issues.append(f"{os.path.basename(f)} [{d.get('target')}]: {len(rows)} rows, expected {exp}")
        for r in rows:
            if r["test_ap"] is None or not np.isfinite(r["test_ap"]) or r["val_ap"] is None or not np.isfinite(r["val_ap"]):
                issues.append(f"{d['config']} [{d['target']}] {r['family']} {r['eval']} {r['rule']}: NaN AP")
                continue
            if "clock" not in d["config"] and r["test_ap"] <= RANDOM[r["eval"]] * 1.02:
                issues.append(f"{d['config']} [{d['target']}] {r['family']} {r['eval']} {r['rule']}: test AP {r['test_ap']:.3f} "
                              f"at/below random {RANDOM[r['eval']]:.3f}")
            if r["eval"] == "main" and abs(r["val_ap"] - r["test_ap"]) > 0.10:
                issues.append(f"{d['config']} [{d['target']}] {r['family']} {r['rule']}: val {r['val_ap']:.3f} vs test {r['test_ap']:.3f}")
        p = f.replace(f"/{d['target']}/", f"/{d['target']}/preds/").replace(".json", ".npz")
        if os.path.exists(p) and os.path.getmtime(p) > now - 3 * 3600:
            z = np.load(p)
            for k in list(z.keys())[:6]:
                if np.ptp(z[k].astype(float)) == 0:
                    issues.append(f"{os.path.basename(p)}: constant predictions in {k}")
    notes.append(f"result files: {n_files}")
    newest = max((os.path.getmtime(f) for f in glob.glob(str(R / "*_*" / "*.json"))), default=0)
    notes.append(f"newest result file written {(now - newest) / 60:.0f} min ago (in {R})")
    if ps and (now - newest) / 60 > 45:
        issues.append(f"jobs are running but no result file has been written in this project for {(now - newest) / 60:.0f} min")
    st = os.statvfs(str(R))
    free_gb = st.f_bavail * st.f_frsize / 1e9
    if free_gb < 5:
        issues.append(f"low disk: {free_gb:.1f} GB free")
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    pages = {l.split(":")[0]: int(l.split(":")[1].strip(" .")) for l in vm.splitlines()[1:] if ":" in l and l.split(":")[1].strip(" .").isdigit()}
    free_mem = (pages.get("Pages free", 0) + pages.get("Pages inactive", 0)) * 16384 / 1e9
    notes.append(f"disk free {free_gb:.0f} GB; memory free+inactive {free_mem:.1f} GB; load {os.getloadavg()[0]:.0f}")
    print("NOTES\n  " + "\n  ".join(notes))
    print("ISSUES\n  " + ("\n  ".join(issues) if issues else "none"))
    sys.exit(1 if issues else 0)


if __name__ == "__main__":
    main()
