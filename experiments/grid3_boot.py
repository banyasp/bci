"""Paired bootstraps for the grid3 winners vs the competitors (time only, random flags), per-second rule.

    python -m experiments.grid3_boot      # after grid3_summary -> results/grid3/boot.csv, BOOT.md

For each test set and category winner (results/grid3/best.json): test alert rates of the winner and of the time-only
model (same training target, same selection rule; results/grid3/<target>/logreg-clock_t_tT) and random flags
(iid uniform, seed 100), on the same 9 games x 14 viewers. Difference in event AP (winner - competitor), with 95%
percentile intervals from 1,000 resamples of GAMES (9 with replacement; a game drawn twice counts twice) and,
separately, of VIEWERS (14 with replacement), and P(difference <= 0).
"""
import json

import numpy as np
import pandas as pd

from . import data as D
from . import grid3 as G

R = D.REPO / "results" / "grid3"
N_BOOT = 1000


def load(cfg, target, family, ev, rule):
    z = np.load(R / target / "preds" / f"{cfg}.npz")
    key = f"test|{family}|{ev}|{rule}|"
    return {int(k.split("|")[-1]): z[k].astype(float) for k in z if k.startswith(key)}


def ap_sel(P, ev, games, viewers):
    Rd, E = {}, {}
    for i, g in enumerate(games):
        Rd[f"{i}_{g}"] = P[g][viewers]
        E[f"{i}_{g}"] = ev[g]
    return G.ap(Rd, E)


def main():
    best = json.loads((R / "best.json").read_text())
    rows, lines = [], ["# Paired bootstraps: winners vs competitors (per-second rule)", ""]
    rng0 = np.random.default_rng(100)
    for ev_name, cats in best.items():
        ev = G.EVAL[ev_name]
        RND = {g: rng0.uniform(size=(14, D.T[g])) for g in D.GAMES}
        lines += [f"## Test set: {'40 big swings' if ev_name == 'main' else 'all 260 plays'}", "",
                  "| Winner | vs | Difference | Games 95% | P(≤0) games | Viewers 95% | P(≤0) viewers |", "|---|---|---|---|---|---|---|"]
        for cat, b in cats.items():
            if b is None or cat == "random" or "unconstrained" in cat:
                continue
            A = load(b["config"], b["target"], b["family"], ev_name, b["rule"])
            comps = {"time only": load("logreg-clock_t_tT", b["target"], "fmri", ev_name, "1se"), "random flags": RND}
            for cname, Bp in comps.items():
                g_all, v_all = list(D.GAMES), np.arange(14)
                d0 = ap_sel(A, ev, g_all, v_all) - ap_sel(Bp, ev, g_all, v_all)
                rng = np.random.default_rng(0)
                dg = [ap_sel(A, ev, list(s), v_all) - ap_sel(Bp, ev, list(s), v_all)
                      for s in (rng.choice(D.GAMES, 9) for _ in range(N_BOOT))]
                dv = [ap_sel(A, ev, g_all, s) - ap_sel(Bp, ev, g_all, s) for s in (rng.choice(14, 14) for _ in range(N_BOOT))]
                r = dict(eval=ev_name, category=cat, config=b["config"], target=b["target"], rule=b["rule"], vs=cname, diff=d0,
                         games_lo=np.percentile(dg, 2.5), games_hi=np.percentile(dg, 97.5), games_p=float(np.mean(np.array(dg) <= 0)),
                         viewers_lo=np.percentile(dv, 2.5), viewers_hi=np.percentile(dv, 97.5), viewers_p=float(np.mean(np.array(dv) <= 0)))
                rows.append(r)
                lines.append(f"| {cat} | {cname} | {d0:+.3f} | [{r['games_lo']:+.3f}, {r['games_hi']:+.3f}] | {r['games_p']:.3f} | "
                             f"[{r['viewers_lo']:+.3f}, {r['viewers_hi']:+.3f}] | {r['viewers_p']:.3f} |")
                print(lines[-1], flush=True)
        lines.append("")
    pd.DataFrame(rows).to_csv(R / "boot.csv", index=False)
    (R / "BOOT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
