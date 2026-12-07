"""Which configs grid3 runs, by phase (2026-12-06 pm). Each entry: (target, config name, {"p": pupil member, "f": fMRI member}).

    python -m experiments.grid3 A      # Gaussian targets (big swings, every play): windows, representations, lightweight
    python -m experiments.grid3 ARCH   # architectures (linear SVM, RBF SVM, MLP) on the main representations
    python -m experiments.grid3 FLAT   # flat-weight targets for the main configs (expected worse; run last)
A late config ("late|...") yields three families at once: pupil only (its pupil member), fMRI only (its fMRI member)
and the late mix, each selected on validation separately for each test set (big swings, all plays).
"""
from . import grid3 as G

GAUSS = ("main_gauss", "all_gauss")
FLAT = ("main_flat", "all_flat")


def A_(member, arch="logreg"):
    member.arch = arch
    return member


def nm(members):
    return "|".join(f"{getattr(m, 'arch', 'logreg')}:{m.name}" for m in members.values())


def _phase_a(targets=GAUSS):
    cfgs = []
    for pa, pr in [(2, 4), (0, 4), (2, 2), (4, 4), (2, 6), (0, 6)]:                 # pupil windows (pupil only)
        cfgs.append({"p": A_(G.Pupil(pa, pr))})
    cfgs.append({"f": A_(G.Clock())})                                                 # time-only competitor
    for at in ("schaefer215", "ho69", "yeo17", "yeo7", "hyp6"):                       # fMRI representations, 0..+6 s
        cfgs.append({"p": A_(G.Pupil(2, 4)), "f": A_(G.Atlas(at, 0, 6))})
    cfgs.append({"p": A_(G.Pupil(2, 4)), "f": A_(G.Corr((1, 2, 3, 5)))})              # voxel shared components
    cfgs.append({"p": A_(G.Pupil(2, 4)), "f": A_(G.TopK("schaefer215", (3, 5, 10, 20)))})   # lightweight
    cfgs.append({"p": A_(G.Pupil(2, 4)), "f": A_(G.TopK("ho69", (3, 5, 10)))})
    for at in ("schaefer215", "ho69"):                                                # fMRI windows
        for pa, pr in [(0, 4), (0, 8), (2, 6)]:
            cfgs.append({"p": A_(G.Pupil(2, 4)), "f": A_(G.Atlas(at, pa, pr))})
    return [(t, nm(c), c) for c in cfgs for t in targets]


def _phase_arch(targets=GAUSS):
    cfgs = []
    for arch, ats in (("svm_lin", ("ho69", "yeo17", "schaefer215")), ("svm_rbf", ("ho69", "yeo17")), ("mlp", ("ho69", "yeo17"))):
        for at in ats:                                   # RBF SVM and MLP skip Schaefer's 1,505 inputs (CPU budget)
            cfgs.append({"p": A_(G.Pupil(0, 4), arch), "f": A_(G.Atlas(at, 0, 6), arch)})
    return [(t, nm(c), c) for c in cfgs for t in targets]


def _phase_flat():
    cfgs = [{"f": A_(G.Clock())}, {"p": A_(G.Pupil(0, 4))}]
    for at in ("schaefer215", "ho69", "yeo7"):
        cfgs.append({"p": A_(G.Pupil(0, 4)), "f": A_(G.Atlas(at, 0, 6))})
    cfgs.append({"p": A_(G.Pupil(0, 4)), "f": A_(G.TopK("schaefer215", (3, 5, 10, 20)))})
    return [(t, nm(c), c) for c in cfgs for t in FLAT]


def _phase_p04(targets=GAUSS):
    """Fusion with the best pupil window from phase A (0..+4 s beat -2..+4 s on validation for both targets)."""
    cfgs = []
    for f in (G.Atlas("schaefer215", 0, 6), G.Atlas("ho69", 0, 6), G.Atlas("yeo17", 0, 6), G.Atlas("yeo7", 0, 6),
              G.Corr((1, 2, 3, 5)), G.TopK("schaefer215", (3, 5, 10, 20)), G.TopK("ho69", (3, 5, 10))):
        cfgs.append({"p": A_(G.Pupil(0, 4)), "f": A_(f)})
    return [(t, nm(c), c) for c in cfgs for t in targets]


def _phase_a2(targets=GAUSS):
    """Phase A's fMRI and fused configs again, with the extended fMRI C grid (up to 0.1) and both selection rules."""
    return [x for x in _phase_a(targets) if "pupil_a" in x[1] and "|" in x[1]]


def _phase_topk(targets=GAUSS):
    """Lightweight models with a FIXED number of regions k (k as a design choice, not a hyperparameter): measurement-cost curve."""
    cfgs = []
    for k in (1, 2, 3, 5, 10, 20):
        cfgs.append({"p": A_(G.Pupil(0, 4)), "f": A_(G.TopK("schaefer215", (k,)))})
    return [(t, nm(c), c) for c in cfgs for t in targets]


PHASES = {"TOPK": _phase_topk, "A2": _phase_a2, "P04": _phase_p04, "A": _phase_a, "ARCH": _phase_arch, "FLAT": _phase_flat,
          "SMOKE": lambda: [("main_gauss", "SMOKE_pupil", {"p": A_(G.Pupil(2, 4))})]}
