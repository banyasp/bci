"""Precision-recall frontier: training on the 40 big swings vs on every play (all 260 win-probability changes).

    python -m experiments.fig_everyplay      # -> figures/frontier_everyplay.png, results/tgt/frontier_everyplay.csv

Test predictions (one held-out game at a time, leave-one-game-out over the 9 games; one viewer per stream, 14 viewers).
Same model in both arms: logistic regression on pupil + logistic regression on fMRI (215 Schaefer parcels), outputs
turned into training percentiles and mixed. Each arm uses one locked setting (C_pupil, C_fMRI, mix weight on pupil)
in all 9 folds: big swings (1e-5, 1e-6, 0.5), every play (1e-5, 1e-4, 0.25), each the modal choice of its own 1-SE run.

Scoring is per event under the main alarm rule (alarm, then 10 s silence), detection window -2..+5 s, over 60 alert
rates. Each dot is one alert rate; the line is that model's Pareto frontier (dots no other dot beats on both recall
and precision).
  Panel A: scored against the 40 big swings (|dWP| >= 0.10), the project target.
  Panel B: scored against all 260 win-probability changes ("did a play just happen?").
"Shifted 3 s": the output for second T is credited to second T + 3; the physical alarm time is unchanged.
The time-only baseline is logistic regression on t and t/T, trained on the target scored in that panel.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data as D
from . import nested as N
from . import tgt_common as TC

P = D.REPO / "results/tgt/preds"
BIG = "late_schaefer215_hard-main__locked_1e-05_1e-06_0.5__sel-locked"
ALL = "late_schaefer215_hard-all__locked_1e-05_0.0001_0.25__sel-locked"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(name, d=0):
    pr = TC.load_preds_file(P / f"{name}_seed0.npz")
    return [(g, np.r_[np.ones(d), r[:-d]] if d else r) for (g, s), r in sorted(pr.items())]


def random_curves(ref, ev):
    cs = []
    for s in range(5):
        rng = np.random.default_rng(100 + s)
        cs.append(TC.curves_ev([(g, rng.uniform(size=len(r))) for g, r in ref], N.WINS["det"], ev))
    return {k: [float(np.nanmean([np.nan if c[k][i] is None else c[k][i] for c in cs])) for i in range(len(N.ALERTS))]
            for k in ("recall", "precision", "fa_min")}


def pareto(r, p):
    pts = sorted([(a, b) for a, b in zip(r, p) if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)],
                 key=lambda x: (-x[0], -x[1]))
    out, best = [], -1
    for a, b in pts:
        if b > best:
            out.append((a, b))
            best = b
    return sorted(out)


def main():
    panels = {"main": ("A. Scored against the 40 big swings (|ΔWP| ≥ 0.10)", "clock2_hard-main__sel-main"),
              "all": ("B. Scored against all 260 win-probability changes", "clock2_hard-all__sel-all")}
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), facecolor="white")
    rows = []
    for ax, (ev_name, (title, clock)) in zip(axes, panels.items()):
        ev = TC.event_times(ev_name)
        models = [
            ("random alarms", None, 0, "#9c9c9c", (0, (1, 2))),
            ("time only (t, t/T)", clock, 0, INK2, (0, (5, 3))),
            ("trained on big swings", BIG, 0, "#257de0", "-"),
            ("trained on every play", ALL, 0, "#f47230", "-"),
            ("trained on every play, shifted 3 s", ALL, 3, "#00b894", "-"),
        ]
        ref = load(ALL)
        for label, name, d, col, ls in models:
            c = random_curves(ref, ev) if name is None else TC.curves_ev(load(name, d), N.WINS["det"], ev)
            ap = N.event_ap(c)
            ok = [(p, fa) for r, p, fa in zip(c["recall"], c["precision"], c["fa_min"])
                  if r is not None and p is not None and np.isfinite(r) and np.isfinite(p) and r >= 0.5]
            p50, fa50 = max(ok) if ok else (np.nan, np.nan)
            rows.append(dict(scored_on=ev_name, model=label, name=name or "random", shift_s=d, event_ap=ap,
                             prec_at_r50=p50, fa_min_at_r50=fa50))
            print(f"{ev_name:<5} {label:<38} event AP {ap:.3f} | P@R50 {p50:.3f} FA/min {fa50:.2f}", flush=True)
            r = np.array([np.nan if v is None else v for v in c["recall"]], float)
            p = np.array([np.nan if v is None else v for v in c["precision"]], float)
            front = pareto(r, p)
            lw = 1.3 if name is None or name.startswith("clock") else 2.2
            if name is not None and not name.startswith("clock"):
                ax.scatter(r, p, s=9, color=col, alpha=0.25, linewidths=0)
            ax.plot(*zip(*front), color=col, linewidth=lw, linestyle=ls, marker="o" if lw > 2 else None,
                    markersize=3.5, label=f"{label}  (AP {ap:.3f})")
        ax.axvline(0.5, color=GRID, linewidth=1, zorder=0)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, None)
        ax.set_xlabel("Recall: share of events with an alarm within −2..+5 s", fontsize=10, color=INK2)
        ax.set_ylabel("Precision: share of alarms that land on an event", fontsize=10, color=INK2)
        ax.set_title(title, fontsize=11.5, color=INK, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9, loc="upper right" if ev_name == "main" else "lower left", labelcolor=INK)
    fig.suptitle("Training on every play vs on big swings only: per-event precision-recall on held-out games",
                 x=0.06, ha="left", fontsize=14, color=INK, y=0.985)
    fig.text(0.06, 0.915,
             "One viewer at a time (14 viewers), pupil + fMRI (215 Schaefer parcels), two logistic regressions mixed, "
             "one locked setting per arm. Lines: each model's Pareto frontier; faint dots: all 60 alert rates. "
             "Alarm rule: buzz, then 10 s silence. AP = event average precision.",
             fontsize=9.5, color=INK2, wrap=True)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.1, wspace=0.16)
    out = D.REPO / "figures/frontier_everyplay.png"
    fig.savefig(out, dpi=140)
    pd.DataFrame(rows).to_csv(D.REPO / "results/tgt/frontier_everyplay.csv", index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
