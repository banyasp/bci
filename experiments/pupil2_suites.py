"""Config suites for round 2 (experiments/pupil2.py). Every suite that was run is listed in results/nested_pupil2/LOG.md."""
from .pupil2 import cfg

ZL = "zl_b30_g0@a0r0"           # the round-1 tunnel z-score, as an ensemble member


def explore1():
    out = []
    # A. z-score variants (no ML: one number, sign picked on training)
    for b in (10, 20, 60, 120):
        out.append(cfg("stump", f"zl_b{b}_g0", 0, 0))
    for g in (2, 5):
        out.append(cfg("stump", f"zl_b30_g{g}", 0, 0))
    for pa, pr in ((0, 1), (1, 1), (0, 2), (1, 2)):
        out.append(cfg("stump", "zl_b30_g0", pa, pr))
    for pa, pr in ((0, 2), (0, 4), (1, 4), (1, 6), (2, 0), (4, 0)):
        out.append(cfg("stump", "zl_b30_g0_max", pa, pr))
    # B. matched filter / small linear models on the baseline-relative trace
    for pa, pr in ((1, 6), (2, 5), (1, 4), (2, 4), (0, 3), (2, 2), (0, 0), (2, 0), (4, 0), (8, 0)):
        for m in ("meandiff", "lda", "logreg"):
            out.append(cfg(m, "zwin4_b30", pa, pr))
    for pa, pr in ((1, 6), (4, 0)):
        out.append(cfg("logreg", "zwin1_b30", pa, pr))
        out.append(cfg("logreg", "dzwin4_b30", pa, pr))
    # D. z-score + small model, mixing weight chosen in the inner loop
    out.append(cfg("ens:stump/1,logreg/0", f"{ZL}&zwin4_b30", 1, 6))
    out.append(cfg("ens:stump/1,logreg/0", f"{ZL}&feat3", 2, 4))
    out.append(cfg("ens:stump/1,logreg/0", f"{ZL}&feat3", 4, 0))
    # with the clock
    out.append(cfg("ens:stump/1,logreg/0", f"{ZL}&clock", 0, 0))
    out.append(cfg("ens:stump/1,logreg/0", f"{ZL}&clock+feat3", 2, 4))
    out.append(cfg("ens:stump/1,logreg/0", f"{ZL}&clock+feat3", 4, 0))
    out.append(cfg("ens:stump/1,logreg/0", f"{ZL}&clock+zwin4_b30", 1, 6))
    out.append(cfg("logreg", "clock+zwin4_b30", 1, 6))
    out.append(cfg("logreg", "clock+zwin4_b30", 4, 0))
    return out


def stim1():
    """Does the pupil add anything beyond the video? Stimulus-only (replicated per viewer, the paired baseline)
    vs stimulus + pupil on the same window."""
    out = []
    for pa, pr in ((0, 0), (2, 0), (4, 0), (2, 2), (2, 4), (0, 6), (2, 6), (1, 6)):
        out.append(cfg("logreg", "stim", pa, pr))
        out.append(cfg("logreg", "stim&feat3", pa, pr))
        out.append(cfg("logreg", "stim&zwin4_b30", pa, pr))
    for pa, pr in ((0, 0), (4, 0), (0, 6), (2, 6)):
        out.append(cfg("ens:stump/1,logreg/0", f"{ZL}&stim", pa, pr))
    for pa, pr in ((0, 0), (4, 0), (0, 6)):
        out.append(cfg("logreg", "clock+stim", pa, pr))
        out.append(cfg("logreg", "clock+stim&zwin4_b30", pa, pr))
    return out


def ant1():
    """Anticipation: is there a slow pre-event build-up (seconds to tens of seconds) in one viewer's pupil?"""
    out = []
    for b, pa in ((60, 5), (60, 10), (120, 10), (120, 20)):
        out.append(cfg("stump", f"zl_b{b}_g0", pa, 0))
    for pa in (10, 20):
        out.append(cfg("logreg", "zwin1_b60", pa, 0))
    out.append(cfg("svm_rbf", "zwin1_b30", 8, 0))      # (svm_rbf zwin1 a4r0 and zwin4 a2r0 dropped for CPU time)
    out.append(cfg("svm_rbf", "feat3", 8, 0))
    out.append(cfg("ens:svm_rbf/9,stump/0", f"feat3&{ZL}", 2, 0, tag="_svmrbf"))
    out.append(cfg("ens:svm_rbf/15,stump/0", f"feat3&{ZL}", 4, 0, tag="_svmrbf"))
    return out


def lr1():
    """Is the pupil 'event response' a leftover light reflex? Same models on the pupil with LAGGED luminance
    (0..5 s) regressed out (pupil2.lum_resid)."""
    out = []
    for v in ("lro", "lr"):          # lro: betas from the viewer's other games; lr: betas within the game
        out += [cfg("stump", f"zl_b30_g0_{v}", 0, 0), cfg("stump", f"zl_b30_g0_max_{v}", 0, 2),
                cfg("logreg", f"feat3_{v}", 2, 4), cfg("logreg", f"feat3_{v}", 4, 0),
                cfg("ens:stump/1,logreg/0", f"zl_b30_g0_{v}@a0r0&feat3_{v}", 4, 0),
                cfg("ens:stump/1,logreg/0", f"zl_b30_g0_{v}@a0r0&feat3_{v}", 2, 4),
                cfg("svm_rbf", f"feat3_{v}", 2, 0), cfg("svm_rbf", f"feat3_{v}", 4, 0)]
    return out


def ens2():
    """Round-2 follow-up on the one thing that helped in explore1: tunnel z-score + small model on another window."""
    E = "ens:stump/1,logreg/0"
    return [cfg(E, f"{ZL}&feat3", 2, 0), cfg(E, f"{ZL}&feat3", 8, 0), cfg(E, f"{ZL}&feat3", 2, 2),
            cfg(E, f"{ZL}&raw20", 2, 0), cfg(E, f"{ZL}&zwin4_b30", 4, 0),
            cfg(E, "zl_b30_g0_max@a0r2&feat3", 2, 4), cfg(E, "zl_b20_g0@a0r0&feat3", 4, 0),
            cfg("ens:stump/1,svm_rbf/0", f"{ZL}&feat3", 2, 4, tag="_svmrbf")]


def stim2():
    """Follow-up of stim1's only win (z-score + stimulus, rank-averaged): does it survive the lag-aware light-reflex
    correction, and do other pupil members help the stimulus model?"""
    E = "ens:stump/1,logreg/0"
    out = [cfg(E, "zl_b30_g0_lro@a0r0&stim", pa, pr) for pa, pr in ((0, 0), (4, 0), (0, 6))]
    out += [cfg(E, "zl_b30_g0_max@a0r2&stim", 0, 2), cfg(E, f"{ZL}&stim", 2, 2), cfg(E, f"{ZL}&stim", 2, 4),
            cfg(E, "zl_b20_g0@a0r0&stim", 0, 0)]
    return out


def nolum1():
    """Deployment-faithful pupil (no video available): the provided same-instant luminance regression undone
    (pupil2.no_lum, approximate). The round-1 / round-2 frontier configs rerun on it."""
    N, E = "_nolum", "ens:stump/1,logreg/0"
    return [cfg("stump", f"zl_b30_g0{N}", 0, 0), cfg(E, f"zl_b30_g0{N}@a0r0&feat3{N}", 4, 0),
            cfg("logreg", f"feat3{N}", 2, 4), cfg("logreg", f"feat3{N}", 4, 0),
            cfg(E, f"zl_b30_g0{N}@a0r0&feat3{N}", 2, 4), cfg("stump", f"zl_b20_g0{N}", 0, 0),
            cfg("stump", f"zl_b30_g0_max{N}", 0, 2), cfg("stump", f"raw20{N}", 2, 2),
            cfg(E, f"zl_b30_g0{N}@a0r0&clock+feat3{N}", 4, 0), cfg("logreg", f"clock+feat3{N}", 2, 4),
            cfg("svm_rbf", f"feat3{N}", 2, 0), cfg("svm_rbf", f"feat3{N}", 4, 0)]


def nolum2():
    """Deployment-faithful follow-ups: more z-score + model ensembles, and slow pre-event build-up (anticipation)."""
    N, E = "_nolum", "ens:stump/1,logreg/0"
    ZN = f"zl_b30_g0{N}@a0r0"
    return [cfg(E, f"{ZN}&feat3{N}", 2, 0), cfg(E, f"{ZN}&feat3{N}", 8, 0), cfg(E, f"{ZN}&feat3{N}", 2, 2),
            cfg(E, f"zl_b30_g0_max{N}@a0r2&feat3{N}", 2, 4), cfg(E, f"zl_b20_g0{N}@a0r0&feat3{N}", 4, 0),
            cfg(E, f"{ZN}&zwin4_b30{N}", 4, 0), cfg(E, f"{ZN}&raw20{N}", 2, 0),
            cfg("ens:stump/1,svm_rbf/0", f"{ZN}&feat3{N}", 4, 0, tag="_svmrbf"),
            cfg("stump", f"zl_b60_g0{N}", 5, 0), cfg("stump", f"zl_b60_g0{N}", 10, 0), cfg("stump", f"zl_b120_g0{N}", 20, 0),
            cfg("logreg", f"zwin1_b60{N}", 10, 0), cfg("logreg", f"zwin1_b60{N}", 20, 0),
            cfg("svm_rbf", f"feat3{N}", 8, 0)]


SUITES = {"explore1": explore1, "stim1": stim1, "ant1": ant1, "lr1": lr1, "ens2": ens2, "stim2": stim2,
          "nolum1": nolum1, "nolum2": nolum2}
