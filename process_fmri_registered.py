"""
Registered fMRI extraction: the fixed version of process_fmri.py.

process_fmri.py placed an MNI atlas on raw scanner-space scans without registering
them, so region labels landed 2-4 cm off (see the ALIGNMENT NOTE comments there).
This script keeps Dylan's overall flow (raw OpenNeuro scans -> region averages ->
cut into games by events.tsv -> 5 s window features) and adds:

  1. Registration: each run's brain-masked mean image is affine-registered to the
     brain-extracted MNI152 template (dipy, mutual information). Per subject, the run
     with the best fit (Dice with the MNI brain mask) is the reference; the other runs
     are rigidly aligned to it and share its MNI transform, so all 3 runs get the same
     labels. (Registering to the whole-head template, as first written, missed by
     15-25 mm on several runs.) Every in-brain scan voxel is then labelled by looking
     up its MNI position in each atlas.
  2. Brain mask: only voxels inside the scan's brain mask are averaged.
  3. Noise regression: white-matter and ventricle (CSF) mean signals are
     regressed out, alongside the same detrend / 0.01 Hz high-pass / z-score.
  4. The first 5 volumes (scanner warm-up) are excluded from cleaning.
  5. Several region sets are extracted from the same pass (see ATLASES below).
  6. Regions with no voxels for a subject are NaN, not silent zeros. Per-run QA is saved.

NOT done (fMRIPrep would do these): per-volume motion correction, field-map
distortion correction, nonlinear registration. DVARS (a motion/artefact proxy)
is saved per second so noisy stretches can be down-weighted.

Outputs in data/fmri_registered/ (subjects 07-20; the same 14 as process_fmri.py; see its README.md):
  subjects.npy                        (14,)
  {atlas}/timeseries_game{g}.npy      (14, T, R)   1 Hz region time series, z-scored
  {atlas}/features_game{g}.npy        (14, T-4, 2R) per 5 s window: [R means, R slopes]
  {atlas}/names.npy                   (R,)
  gm6mm/timeseries_game{g}.npy        (14, T, 7565) float16 grey-matter voxels at 6 mm (no features; not in git)
  gm6mm/coords.npy                    (7565, 3)    MNI mm of each 6 mm voxel
  dvars/game{g}.npy                   (14, T)      DVARS, % signal
  qa/qa.csv, qa/overlays/*.png        registration quality and overlays per run
                                (mni_dice: scan brain mask vs MNI brain mask; template_overlap: fraction of
                                the scan brain mask inside the MNI brain; direct_vs_used_mm: how far the run's
                                own MNI registration was from the one used; affine: MNI->scan world matrix)

Atlases: ho69 (Dylan's 69 Harvard-Oxford regions, same order), schaefer215
(Schaefer 200 + 15 Harvard-Oxford subcortical), yeo7, yeo17 (merged from Schaefer
parcels), hyp6 (V1, vmPFC, precuneus, hippocampus, NAcc, VTA).

Usage:
  python process_fmri_registered.py                    # all subjects, then assemble
  python process_fmri_registered.py --subjects 07 08   # just these (checkpointed)
  python process_fmri_registered.py --assemble         # only build outputs from checkpoints
Requires: nibabel nilearn dipy scipy pandas requests matplotlib
"""
import argparse
import gc
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import requests
from dipy.align.imaffine import AffineRegistration, MutualInformationMetric
from dipy.align.transforms import AffineTransform3D, RigidTransform3D, TranslationTransform3D
from nilearn import datasets, image, masking, plotting, signal
from scipy import sparse

# ==================== SETTINGS ====================
S3_BASE = "https://s3.amazonaws.com/openneuro.org/ds003338"
SUBJECTS = ["07", "08", "09", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20"]
RUNS = [1, 2, 3]
TR = 1.0
N_WARMUP = 5            # first volumes excluded from cleaning (non-steady-state)
GM_RES_MM = 6
WINDOW_S = 5
STEP_S = 1
GAME_LENGTHS = {1: 374, 2: 411, 3: 442, 4: 413, 5: 376, 6: 329, 7: 346, 8: 453, 9: 354}
OUT_DIR = os.path.join("data", "fmri_registered")
TMP_DIR = "tmp_fmri_registered"          # downloads (deleted after each run) + checkpoints
NILEARN_DIR = os.path.join(TMP_DIR, "nilearn_data")
REGION_ATLASES = ["ho69", "schaefer215", "yeo7", "yeo17", "hyp6"]
# ==================================================


def _img(maps):
    return maps if hasattr(maps, "get_fdata") else nib.load(maps)


def _labels(img):
    return np.rint(img.get_fdata()).astype(np.int32)


def load_sources():
    """Source atlases in MNI space, each kept at its own resolution: name -> (int array, affine)."""
    ho_c = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm", data_dir=NILEARN_DIR, verbose=0)
    ho_s = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm", data_dir=NILEARN_DIR, verbose=0)
    sch7 = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2, data_dir=NILEARN_DIR, verbose=0)
    sch17 = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=17, resolution_mm=2, data_dir=NILEARN_DIR, verbose=0)
    jul = datasets.fetch_atlas_juelich("maxprob-thr25-2mm", data_dir=NILEARN_DIR, verbose=0)
    pauli = datasets.fetch_atlas_pauli_2017(atlas_type="deterministic", data_dir=NILEARN_DIR, verbose=0)
    for a in (ho_c, ho_s, jul, pauli):
        assert str(a.labels[0]) == "Background"

    gm = datasets.load_mni152_gm_mask(resolution=2)
    gm6 = image.resample_img(gm, target_affine=np.diag([GM_RES_MM] * 3), interpolation="nearest",
                             force_resample=True, copy_header=True)
    gm6_mask = gm6.get_fdata() > 0
    gm6_lab = np.zeros(gm6_mask.shape, np.int32)
    gm6_lab[gm6_mask] = np.arange(1, gm6_mask.sum() + 1)
    gm6_coords = nib.affines.apply_affine(gm6.affine, np.argwhere(gm6_mask))

    src = {}
    for key, a in [("ho_c", ho_c), ("ho_s", ho_s), ("sch7", sch7), ("sch17", sch17), ("jul", jul), ("pauli", pauli)]:
        im = _img(a.maps)
        src[key] = (_labels(im), im.affine)
    src["gm6"] = (gm6_lab, gm6.affine)

    names = {k: [str(l) for l in a.labels] for k, a in
             [("ho_c", ho_c), ("ho_s", ho_s), ("sch7", sch7), ("sch17", sch17), ("jul", jul), ("pauli", pauli)]}
    return src, names, gm6_coords


def define_atlases(names):
    """Region names per output atlas, and how to compute each native voxel's label from source labels."""
    hc, hs = names["ho_c"], names["ho_s"]
    n_cort = len(hc) - 1
    ho69 = [f"cort_{l}" for l in hc[1:]] + [f"sub_{l}" for l in hs[1:]]

    nonbrain = ("White Matter", "Cerebral Cortex", "Ventricle")
    sub_keep = [i for i, l in enumerate(hs) if i > 0 and not any(k in l for k in nonbrain)]
    sch = [l.replace("7Networks_", "") for l in names["sch7"][1:]]
    schaefer215 = sch + [f"sub_{hs[i]}" for i in sub_keep]

    def nets(lbls):
        return sorted({l.split("_")[2] for l in lbls[1:]}, key=lambda n: [l.split("_")[2] for l in lbls[1:]].index(n))
    yeo7, yeo17 = nets(names["sch7"]), nets(names["sch17"])

    hyp6 = ["V1", "vmPFC", "precuneus", "hippocampus", "NAcc", "VTA"]
    return dict(ho69=ho69, schaefer215=schaefer215, yeo7=yeo7, yeo17=yeo17, hyp6=hyp6), sub_keep, n_cort


def lookup(src_arr, src_aff, mni_xyz):
    """Label of each MNI point (N, 3) in one source atlas (nearest voxel; 0 if outside)."""
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(src_aff), mni_xyz)).astype(int)
    ok = np.all((ijk >= 0) & (ijk < np.array(src_arr.shape)), axis=1)
    out = np.zeros(len(mni_xyz), np.int32)
    out[ok] = src_arr[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    return out


def native_labels(mni_xyz, src, names, atlas_names, sub_keep, n_cort):
    """For every in-brain scan voxel: its label (0 = none) in every output atlas, plus nuisance masks."""
    L = {k: lookup(*src[k], mni_xyz) for k in src}
    hc, hs = names["ho_c"], names["ho_s"]
    out = {}

    out["ho69"] = np.where(L["ho_c"] > 0, L["ho_c"], np.where(L["ho_s"] > 0, L["ho_s"] + n_cort, 0))

    sub_map = np.zeros(len(hs), np.int32)
    for j, i in enumerate(sub_keep):
        sub_map[i] = 201 + j
    out["schaefer215"] = np.where(L["sch7"] > 0, L["sch7"], sub_map[L["ho_s"]])

    for key, an, srckey in [("yeo7", atlas_names["yeo7"], "sch7"), ("yeo17", atlas_names["yeo17"], "sch17")]:
        parcel_net = np.array([0] + [an.index(l.split("_")[2]) + 1 for l in names[srckey][1:]], np.int32)
        out[key] = parcel_net[L[srckey]]

    hyp = np.zeros(len(mni_xyz), np.int32)
    masks = [  # subcortical first; later ones only fill unlabelled voxels
        (6, L["pauli"] == names["pauli"].index("VTA")),
        (5, np.isin(L["ho_s"], [hs.index("Left Accumbens"), hs.index("Right Accumbens")])),
        (4, np.isin(L["ho_s"], [hs.index("Left Hippocampus"), hs.index("Right Hippocampus")])),
        (1, L["jul"] == names["jul"].index("GM Visual cortex V1 BA17")),
        (3, L["ho_c"] == hc.index("Precuneous Cortex")),
        (2, np.isin(L["ho_c"], [hc.index("Frontal Medial Cortex"), hc.index("Subcallosal Cortex")])),
    ]
    for val, m in masks:
        hyp[(hyp == 0) & m] = val
    out["hyp6"] = hyp

    out["gm6"] = L["gm6"]
    wm = np.isin(L["ho_s"], [hs.index("Left Cerebral White Matter"), hs.index("Right Cerebral White Matter")]) & (L["ho_c"] == 0)
    csf = np.isin(L["ho_s"], [hs.index("Left Lateral Ventricle"), hs.index("Right Lateral Ventricle")])
    return out, wm, csf


def average_matrix(labels, n):
    """Sparse (n, n_vox) matrix whose product with voxel data gives per-label means."""
    vox = np.flatnonzero(labels > 0)
    rows = labels[vox] - 1
    counts = np.bincount(rows, minlength=n)
    M = sparse.csr_matrix((1.0 / counts[rows], (rows, vox)), shape=(n, len(labels)))
    return M, counts


def load_template():
    """Brain-extracted MNI152 template and its brain mask.

    nilearn's load_mni152_template() is a whole-head T1 (voxels > 0 cover ~4000 cm3). Registering the EPI mean to
    it failed by 15-25 mm on some runs (e.g. sub-11 run-02), so both images are brain-extracted before registration.
    """
    tmpl = datasets.load_mni152_template(resolution=2)
    bm = image.resample_to_img(datasets.load_mni152_brain_mask(resolution=2), tmpl, interpolation="nearest",
                               force_resample=True, copy_header=True)
    mask = bm.get_fdata() > 0
    return nib.Nifti1Image(tmpl.get_fdata() * mask, tmpl.affine), mask


def _optimize(static_img, moving_img, transforms):
    reg = AffineRegistration(metric=MutualInformationMetric(nbins=32), level_iters=[1000, 200, 50],
                             sigmas=[3, 1, 0], factors=[4, 2, 1], verbosity=0)
    x = "mass"
    for T in transforms:
        x = reg.optimize(static_img.get_fdata(), moving_img.get_fdata(), T, None,
                         static_grid2world=static_img.affine, moving_grid2world=moving_img.affine,
                         starting_affine=x).affine
    return x


def register_to_mni(mean_img, brain, template):
    """Affine (translation -> rigid -> affine) registration of the brain-masked mean image to the brain-extracted
    template; returns the static(MNI)->moving(native) world matrix."""
    moving = nib.Nifti1Image(mean_img.get_fdata() * brain, mean_img.affine)
    return _optimize(template, moving, (TranslationTransform3D(), RigidTransform3D(), AffineTransform3D()))


def register_rigid(ref_img, mean_img):
    """Within-subject rigid registration; returns the ref(native world)->run(native world) matrix."""
    return _optimize(ref_img, mean_img, (TranslationTransform3D(), RigidTransform3D()))


def mni_dice(x, mean_img, brain, tmask, taff):
    """Dice between the scan's EPI brain mask and the MNI brain mask mapped into the scan, and the fraction of the
    scan's brain mask that falls inside the MNI brain mask."""
    ijk = np.indices(brain.shape).reshape(3, -1).T
    mni = nib.affines.apply_affine(np.linalg.inv(x), nib.affines.apply_affine(mean_img.affine, ijk))
    tw = lookup(tmask.astype(np.int32), taff, mni).reshape(brain.shape) > 0
    inter = (tw & brain).sum()
    return 2 * inter / (tw.sum() + brain.sum()), inter / brain.sum(), tw


def download_with_retry(url, dst_path, retries=8):
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=(15, 60)) as r:
                r.raise_for_status()
                with open(dst_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
            return
        except Exception as e:
            print(f"    retry {attempt}/{retries}: {e}", flush=True)
            if os.path.exists(dst_path):
                os.remove(dst_path)
            time.sleep(min(60, 10 * attempt))   # back off: survives short network / DNS outages
    raise RuntimeError(f"Failed to download {url}")


def clean(ts, confounds):
    """Detrend + 0.01 Hz high-pass + z-score, regressing confounds; NaN columns stay NaN. Warm-up rows -> NaN."""
    out = np.full(ts.shape, np.nan, np.float32)
    good = ~np.isnan(ts).any(0)
    if good.any():
        out[N_WARMUP:, good] = signal.clean(ts[N_WARMUP:, good], confounds=confounds[N_WARMUP:], detrend=True,
                                            standardize="zscore_sample", high_pass=0.01, t_r=TR)
    return out


def prepare_run(sub, run, template, tmask):
    """Download one run, compute its mean image and EPI brain mask, and register it directly to MNI."""
    os.makedirs(TMP_DIR, exist_ok=True)
    stem = f"sub-{sub}/ses-01/func/sub-{sub}_ses-01_task-view_run-0{run}"
    ev_path = os.path.join(TMP_DIR, f"sub-{sub}_run-0{run}_events.tsv")
    download_with_retry(f"{S3_BASE}/{stem}_events.tsv", ev_path)
    ev = pd.read_csv(ev_path, sep="\t")
    os.remove(ev_path)
    nii = os.path.join(TMP_DIR, f"sub-{sub}_run-0{run}.nii.gz")
    t0 = time.time()
    download_with_retry(f"{S3_BASE}/{stem}_bold.nii.gz", nii)
    t_dl = time.time() - t0

    img = nib.load(nii)
    data = img.get_fdata(dtype=np.float32)
    mean_img = nib.Nifti1Image(data[..., N_WARMUP:].mean(-1), img.affine)
    del data
    gc.collect()
    brain = masking.compute_epi_mask(mean_img).get_fdata() > 0

    t1 = time.time()
    x = register_to_mni(mean_img, brain, template)
    t_reg = time.time() - t1
    dice = mni_dice(x, mean_img, brain, tmask, template.affine)[0]
    return dict(nii=nii, ev=ev, mean=mean_img, brain=brain, x_direct=x, dice_direct=dice,
                download_s=round(t_dl), register_s=round(t_reg))


def choose_transforms(runs, tmask, template):
    """One registration per subject: the run whose direct MNI registration fits best (highest Dice) is the
    reference; every other run is rigidly aligned to it (same contrast, so this is reliable) and inherits its MNI
    transform. Returns {run: (x, qa_extra)}."""
    ref = max(runs, key=lambda r: runs[r]["dice_direct"])
    pts = nib.affines.apply_affine(template.affine, np.argwhere(tmask))
    out = {}
    for r, R in runs.items():
        if r == ref:
            x, shift = R["x_direct"], 0.0
        else:
            rig = register_rigid(runs[ref]["mean"], R["mean"])
            x = rig @ runs[ref]["x_direct"]
            shift = float(np.linalg.norm(nib.affines.apply_affine(rig, pts) - pts, axis=1).mean())
        # disagreement between this run's own MNI registration and the one used (large = direct one failed)
        disagree = float(np.linalg.norm(nib.affines.apply_affine(R["x_direct"], pts) -
                                        nib.affines.apply_affine(x, pts), axis=1).mean())
        out[r] = (x, dict(ref_run=ref, dice_direct=round(float(R["dice_direct"]), 3),
                          head_shift_to_ref_mm=round(shift, 1), direct_vs_used_mm=round(disagree, 1),
                          affine=" ".join(f"{v:.4f}" for v in x[:3].ravel())))
    return out


def process_run(sub, run, R, x, qa_extra, src, names, atlas_names, sub_keep, n_cort, template, tmask, qa_dir):
    nii, ev, mean_img, brain = R["nii"], R["ev"], R["mean"], R["brain"]
    img = nib.load(nii)
    data = img.get_fdata(dtype=np.float32)
    n_t = data.shape[-1]

    ijk = np.argwhere(brain)
    mni = nib.affines.apply_affine(np.linalg.inv(x), nib.affines.apply_affine(img.affine, ijk))
    labs, wm, csf = native_labels(mni, src, names, atlas_names, sub_keep, n_cort)

    vox = data[brain]                      # (n_vox, T)
    del data
    gc.collect()

    # nuisance signals and DVARS (on raw, mean-scaled data)
    g_mean = vox[:, N_WARMUP:].mean()
    confounds = np.column_stack([vox[wm].mean(0), vox[csf].mean(0)]).astype(np.float64)
    dv = np.r_[np.nan, np.sqrt((np.diff(vox, axis=1) ** 2).mean(0))] / g_mean * 100
    dv[:N_WARMUP + 1] = np.nan

    ts = {}
    qa = dict(subject=sub, run=run, n_vols=n_t, download_s=R["download_s"], register_s=R["register_s"],
              brain_vox=int(brain.sum()), wm_vox=int(wm.sum()), csf_vox=int(csf.sum()))
    for key in REGION_ATLASES + ["gm6"]:
        n = len(atlas_names[key]) if key != "gm6" else int(src["gm6"][0].max())
        M, counts = average_matrix(labs[key], n)
        raw = (M @ vox).T.astype(np.float64)       # (T, n)
        raw[:, counts == 0] = np.nan
        ts[key] = clean(raw, confounds)
        qa[f"{key}_empty"] = int((counts == 0).sum())
        if key == "hyp6":
            for nm, c in zip(atlas_names["hyp6"], counts):
                qa[f"vox_{nm}"] = int(c)
    qa["ho69_labelled_frac"] = round(float((labs["ho69"] > 0).mean()), 3)

    # registration check against the MNI *brain* mask (the whole-head template is > 0 almost everywhere):
    # template_overlap = fraction of the scan's brain mask inside the MNI brain; mni_dice = Dice of the two masks
    dice, overlap, tw = mni_dice(x, mean_img, brain, tmask, template.affine)
    qa["template_overlap"] = round(float(overlap), 3)
    qa["mni_dice"] = round(float(dice), 3)
    qa.update(qa_extra)

    # overlay of ho69 labels on the scan, with the MNI brain outline (red) for eyeballing
    lab_vol = np.zeros(brain.shape, np.int16)
    lab_vol[brain] = labs["ho69"]
    fig = plt.figure(figsize=(11, 3.2))
    disp = plotting.plot_roi(nib.Nifti1Image(lab_vol, img.affine), bg_img=mean_img, display_mode="ortho",
                             cmap="tab20", alpha=0.45, draw_cross=False, annotate=False, black_bg=True, figure=fig,
                             title=f"sub-{sub} run-0{run}: Harvard-Oxford regions + MNI brain outline (red)")
    disp.add_contours(nib.Nifti1Image(tw.astype(np.float32), img.affine), levels=[0.5], colors="r", linewidths=1)
    fig.savefig(os.path.join(qa_dir, f"sub-{sub}_run-0{run}.png"), dpi=90, facecolor="black")
    plt.close(fig)

    del vox
    os.remove(nii)
    gc.collect()

    games = {}
    for _, row in ev.iterrows():
        g, onset, L = int(row["trial_type"]), int(round(float(row["onset"]))), GAME_LENGTHS[int(row["trial_type"])]
        seg = {k: v[onset:onset + L] for k, v in ts.items()}
        seg["dvars"] = dv[onset:onset + L, None]
        short = L - len(seg["dvars"])
        if short > 0:  # edge-pad like process_fmri.py
            seg = {k: np.pad(v, ((0, short), (0, 0)), mode="edge") for k, v in seg.items()}
        qa[f"game{g}_padded_s"] = int(max(short, 0))
        games[g] = seg
    return games, qa


def window_features(ts):
    """(T, R) -> (T-4, 2R): 5 s window mean and least-squares slope per region (same as process_fmri.py)."""
    t = np.arange(WINDOW_S, dtype=np.float64)
    tc = t - t.mean()
    out = []
    for s in range(0, len(ts) - WINDOW_S + 1, STEP_S):
        w = ts[s:s + WINDOW_S].astype(np.float64)
        m = w.mean(0)
        out.append(np.concatenate([m, (tc[:, None] * (w - m)).sum(0) / (tc ** 2).sum()]))
    return np.array(out, np.float32)


def assemble(atlas_names, gm6_coords):
    os.makedirs(OUT_DIR, exist_ok=True)
    ck = {s: np.load(os.path.join(TMP_DIR, f"ckpt_sub-{s}.npz")) for s in SUBJECTS
          if os.path.exists(os.path.join(TMP_DIR, f"ckpt_sub-{s}.npz"))}
    missing = [s for s in SUBJECTS if s not in ck]
    if missing:
        raise SystemExit(f"Missing checkpoints for {missing}; run them first.")
    for key in REGION_ATLASES:
        os.makedirs(os.path.join(OUT_DIR, key), exist_ok=True)
        np.save(os.path.join(OUT_DIR, key, "names.npy"), np.array(atlas_names[key]))
    for d in ("gm6mm", "dvars", "qa"):
        os.makedirs(os.path.join(OUT_DIR, d), exist_ok=True)
    np.save(os.path.join(OUT_DIR, "gm6mm", "coords.npy"), gm6_coords.astype(np.float32))
    np.save(os.path.join(OUT_DIR, "subjects.npy"), np.array(SUBJECTS))
    for g in range(1, 10):
        for key in REGION_ATLASES:
            arr = np.stack([ck[s][f"g{g}_{key}"] for s in SUBJECTS]).astype(np.float32)
            np.save(os.path.join(OUT_DIR, key, f"timeseries_game{g}.npy"), arr)
            np.save(os.path.join(OUT_DIR, key, f"features_game{g}.npy"),
                    np.stack([window_features(a) for a in arr]))
        np.save(os.path.join(OUT_DIR, "gm6mm", f"timeseries_game{g}.npy"),
                np.stack([ck[s][f"g{g}_gm6"] for s in SUBJECTS]).astype(np.float16))
        np.save(os.path.join(OUT_DIR, "dvars", f"game{g}.npy"),
                np.stack([ck[s][f"g{g}_dvars"][:, 0] for s in SUBJECTS]).astype(np.float32))
    qa = pd.concat([pd.read_csv(os.path.join(TMP_DIR, f"qa_sub-{s}.csv")) for s in SUBJECTS])
    qa.to_csv(os.path.join(OUT_DIR, "qa", "qa.csv"), index=False)
    print(f"Assembled {len(SUBJECTS)} subjects into {OUT_DIR}/")
    print(qa[["subject", "run", "ref_run", "mni_dice", "template_overlap", "direct_vs_used_mm", "ho69_labelled_frac",
              "ho69_empty", "vox_VTA", "vox_NAcc"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=SUBJECTS)
    ap.add_argument("--assemble", action="store_true", help="only build outputs from existing checkpoints")
    args = ap.parse_args()

    os.makedirs(TMP_DIR, exist_ok=True)
    qa_dir = os.path.join(OUT_DIR, "qa", "overlays")
    os.makedirs(qa_dir, exist_ok=True)
    src, names, gm6_coords = load_sources()
    atlas_names, sub_keep, n_cort = define_atlases(names)
    atlas_names["gm6"] = None

    if not args.assemble:
        template, tmask = load_template()
        for sub in args.subjects:
            ckpt = os.path.join(TMP_DIR, f"ckpt_sub-{sub}.npz")
            if os.path.exists(ckpt):
                print(f"sub-{sub}: checkpoint exists, skipping")
                continue
            t0 = time.time()
            runs = {run: prepare_run(sub, run, template, tmask) for run in RUNS}   # all 3 runs on disk (~2 GB)
            xs = choose_transforms(runs, tmask, template)
            print(f"sub-{sub}: downloaded + registered in {time.time() - t0:.0f}s; reference run-0{xs[RUNS[0]][1]['ref_run']}; "
                  + ", ".join(f"run-0{r} direct dice {runs[r]['dice_direct']:.3f} / differs {xs[r][1]['direct_vs_used_mm']} mm"
                              for r in RUNS), flush=True)
            games, qas = {}, []
            for run in RUNS:
                t1 = time.time()
                g, qa = process_run(sub, run, runs[run], *xs[run], src, names, atlas_names, sub_keep, n_cort,
                                    template, tmask, qa_dir)
                games.update(g)
                qas.append(qa)
                print(f"sub-{sub} run-0{run}: games {sorted(g)} | extract {time.time() - t1:.0f}s "
                      f"(download {qa['download_s']}s, register {qa['register_s']}s) | "
                      f"MNI dice {qa['mni_dice']:.3f}, template overlap {qa['template_overlap']:.3f}", flush=True)
            np.savez(ckpt, **{f"g{g}_{k}": v for g, seg in games.items() for k, v in seg.items()})
            pd.DataFrame(qas).to_csv(os.path.join(TMP_DIR, f"qa_sub-{sub}.csv"), index=False)

    if args.assemble or set(args.subjects) == set(SUBJECTS):
        assemble(atlas_names, gm6_coords)


if __name__ == "__main__":
    main()
