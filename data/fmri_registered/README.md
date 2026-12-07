# fMRI, registered to MNI (`process_fmri_registered.py`)

This folder replaces `data/processed/fmri_*`. Those files are kept for reference, but their region labels are misplaced: the atlas was never registered to each subject's brain.

- **Subjects:** 14 (`subjects.npy`: 07–20). Index *i* here is the same person as pupil index *i* + 2.
- **Timing:** 1 Hz, cut to the game clips. Game lengths `T` = 374, 411, 442, 413, 376, 329, 346, 453, 354 s.
- **Cleaning:** each run's mean EPI was registered to the MNI152 brain (affine, mutual information). Every series was then high-passed at 0.01 Hz and z-scored, with white-matter and CSF signals regressed out.

## Layout

```
subjects.npy                      (14,)
<atlas>/timeseries_game{g}.npy    (14, T, R)     float32, region means
<atlas>/features_game{g}.npy      (14, T-4, 2R)  per 5 s window k (seconds k..k+4): [R means, R slopes]
<atlas>/names.npy                 (R,)
gm6mm/timeseries_game{g}.npy      (14, T, 7565)  float16, grey-matter voxels on a 6 mm grid  (not in git)
gm6mm/coords.npy                  (7565, 3)      MNI mm of each voxel
dvars/game{g}.npy                 (14, T)        DVARS (motion/artefact proxy); down-weight high values
qa/qa.csv                         one row per run: registration Dice, voxel counts per region, affine
qa/overlays/sub-XX_run-0Y.png     atlas on the subject's mean EPI, MNI brain outline in red
```

## Atlases

| Folder | R | Regions |
|---|---|---|
| `hyp6` | 6 | V1, vmPFC, precuneus, hippocampus, NAcc, VTA |
| `yeo7` / `yeo17` | 7 / 17 | large-scale networks (merged from Schaefer parcels) |
| `ho69` | 69 | Harvard-Oxford, same order as Dylan's `fmri_roi_names.npy`. Indices 48, 49, 50, 59, 60, 61 are not brain regions (white matter, ventricles, leftover cortex): exclude them. |
| `schaefer215` | 215 | Schaefer 200 cortical + 15 Harvard-Oxford subcortical. `features_game*.npy` is not in git; rebuild it from the time series (below). |

## Not in git

`gm6mm/timeseries_game*.npy` (722 MB) and `schaefer215/features_game*.npy` (80 MB) are not in git. To rebuild them:

- **Schaefer features:** recompute from `schaefer215/timeseries_game*.npy` with `window_features` in `process_fmri_registered.py`. This takes seconds.
- **Everything:** `python process_fmri_registered.py --assemble` rebuilds all outputs from the per-subject checkpoints in `tmp_fmri_registered/` (local only, 1.5 GB).
- **No checkpoints:** a full rerun downloads from S3 and takes about 2–3 h.

## Data quality

- **Registration:**
  - Dice with the MNI brain mask is 0.937–0.959 for all 42 runs.
  - Each subject's runs share the transform of their best-fitting run.
  - Every region has voxels for every subject, so there are no NaN columns.
- **gm6mm:** voxels outside a subject's field of view are NaN (102–501 per subject); 6,387 voxels are valid in all 14 subjects.
- **Reliable regions:** visual cortex (lingual, occipital pole, fusiform, calcarine) and auditory cortex (superior temporal) have the highest inter-subject correlation, 0.35–0.5.
- **Unreliable regions:**
  - VTA is 1–9 voxels per run: treat it as noise.
  - NAcc, pallidum, hippocampus, amygdala and brainstem have inter-subject correlation 0.01–0.05.
  - Orbitofrontal cortex and vmPFC lose some signal to dropout.
- **Weakest subjects:** sub-18 has the lowest inter-subject correlation (0.08), then sub-16 and sub-17 (about 0.12).
- **Not done:** per-volume motion correction and distortion correction (fMRIPrep would do these). Use `dvars` to down-weight bad seconds.
