"""Paired bootstraps (games, viewers) of per-second-rule event AP (experiments/rule_perseconds.py).

    python -m experiments.rule_perseconds_boot     # -> results/stable/rule_perseconds_boot.txt
"""
from . import nested as N
from . import paired_v2 as PV
from . import rule_perseconds as RP

PAIRS = [
    ("late_logreg_pupil+schaefer215_a0r6_gauss3__locked_everyplay", "pupil_raw", "clock2_hard-main__sel-main", "tgt"),
    ("late_logreg_pupil+ho69_a0r6_gauss3__locked", "pupil_raw", "clock2_hard-main__sel-main", "tgt"),
    ("late_logreg_pupil+schaefer215_a0r6_gauss3__locked_everyplay", "pupil_raw", "late_logreg_pupil+ho69_a0r6_gauss3__locked", "pupil_raw"),
    ("pupil_logreg_pupil_a0r6_gauss3__locked", "pupil_raw", "clock2_hard-main__sel-main", "tgt"),
]


def main():
    N.curves = lambda preds, win: RP.curves_perseconds(preds)
    with open(RP.R / "stable" / "rule_perseconds_boot.txt", "w") as f:
        for A, dA, B, dB in PAIRS:
            r = PV.boot(A, "results/" + dA, B, "results/" + dB, n_boot=200)
            line = (f"[per-second rule] {A} ({r['A']:.3f}) - {B} ({r['B']:.3f}) = {r['diff']:+.3f} | games 95% "
                    f"[{r['game'][0]:+.3f}, {r['game'][1]:+.3f}] P<=0 {r['game'][2]:.3f} | viewers 95% "
                    f"[{r['viewer'][0]:+.3f}, {r['viewer'][1]:+.3f}] P<=0 {r['viewer'][2]:.3f}")
            print(line, flush=True)
            f.write(line + "\n")


if __name__ == "__main__":
    main()
