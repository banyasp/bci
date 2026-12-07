# AGENTS.md

**Task:** predict big win-probability swings in 9 basketball clips from pupil and fMRI recorded while people watched them. Framing: online detection. At second *t*, using data up to *t*, did an event just happen?

## Conventions
- Games `g` = 1–9. Length `T` (seconds): 374, 411, 442, 413, 376, 329, 346, 453, 354.
- Base time unit is 1 s. Pupil is 20 Hz (sample `i` is at `i/20` s).
- Windows: 5 s long, 1 s step, so `T−4` per game. Window `k` covers seconds `k..k+4`.
- `code/` is the dataset provider's original code. Ignore it.

## Targets (`data/labels/`, built by `build_possessions.py` → `build_labels.py`)
| File | Shape | Meaning |
|---|---|---|
| `labels_game{g}.npy` | (T,) int8 | 1 at the second of a win-probability swing of 10 points or more |
| `labels_windows_game{g}.npy` | (T−4,) int8 | 1 if any event falls in window k. **Not lag-aware**; prefer building targets from `labels_game` |
| `possessions.csv` | 260 rows | One row per win-probability change: `game, time_s, play, wp_before, wp_after, dwp, abs_dwp, event, event_top10, direction` |

There are 40 events in 3,498 s (1.1%). Events per game: 5, 9, 9, 6, 1, 7, **0**, 3, **0**.

## Pupil inputs (`data/processed/`, built by `process_pupil.py`)
**Changed 2026-12-06 (Dylan, commits 5f12145, 8d05284):** luminance regression switched off, 14 subjects only.
| File | Shape | Notes |
|---|---|---|
| `pupil_game{g}.npy` | (14, 20T) float32 | Blink-cleaned, low-passed, z-scored per subject over all 9 games. **No luminance or motion regression.** Not high-passed. |
| `features_game{g}.npy` | (14, T−4, 3) | Per window: `[peak − first sample, slope, area under curve − baseline]`, from the raw trace |
| `subject_ids.npy` | (14,) | `7, 8, …, 20` (the fMRI subjects, same order) |
| `missing_rates.csv` | subject × game | Pre-padding blink/dropout %. Use as weights. |

- The old arrays (16 subjects incl. "1" and "4", luminance regressed out by one same-instant OLS per subject × game) are loaded from `data/processed_lumreg_v1/`, which is not in git: it is byte-identical to `data/processed/` at commit 4f02b18. Restore it with `mkdir -p data/processed_lumreg_v1 && git archive 4f02b18 data/processed | tar -x --strip-components=2 -C data/processed_lumreg_v1`. `E590_PUPIL=lumreg_v1` makes `experiments/` load them, to reproduce results from before 2026-12-06 ~11:15. Old array = OLS residual of the new one on [1, luminance], exactly.
- `"_nolum"` pupil inputs in `experiments/pupil2.py` used to undo the regression approximately; with the raw arrays they are the identity.

## fMRI inputs (`data/fmri_registered/`, built by `process_fmri_registered.py`)
14 subjects (07–20). 1 Hz, z-scored, registered to MNI, white matter and CSF regressed out.

Layout and data-quality notes: `data/fmri_registered/README.md`.

| File | Shape |
|---|---|
| `subjects.npy` | (14,) `07`–`20` |
| `{atlas}/timeseries_game{g}.npy` | (14, T, R) float32 |
| `{atlas}/features_game{g}.npy` | (14, T−4, 2R): `[R window means, R window slopes]`. Not in git for `schaefer215`. |
| `{atlas}/names.npy` | (R,) |
| `gm6mm/timeseries_game{g}.npy` | (14, T, 7565) float16. Grey-matter voxels at 6 mm. Not in git. Voxels outside a subject's field of view are NaN (102–501 per subject; 6,387 valid in all 14). |
| `gm6mm/coords.npy` | (7565, 3) MNI mm |
| `dvars/game{g}.npy` | (14, T). Motion/artefact proxy. Use to down-weight noisy seconds. |
| `qa/qa.csv`, `qa/overlays/*.png` | Per-run registration QA (`mni_dice`, voxel counts, reference run) |

| Atlas | R | Contents |
|---|---|---|
| `hyp6` | 6 | V1, vmPFC, precuneus, hippocampus, NAcc, VTA |
| `yeo7` / `yeo17` | 7 / 17 | Large-scale brain networks |
| `ho69` | 69 | Harvard-Oxford regions. Indices 48, 49, 50, 59, 60, 61 are white matter, ventricles and leftover cortex, i.e. not regions. Exclude them. |
| `schaefer215` | 215 | Schaefer 200 cortical parcels + 15 subcortical |

- No atlas region is NaN in the current outputs (the code would set empty regions to NaN).
- Low-SNR regions: VTA (1–9 voxels per run, treat as noise); NAcc, pallidum, hippocampus, amygdala and brainstem (inter-subject correlation 0.01–0.05); orbitofrontal/vmPFC are partly lost to signal dropout. Visual and auditory cortex are the reliable regions.
- No per-volume motion correction or distortion correction. Use `dvars` to down-weight bad seconds.
- **Don't use `data/processed/fmri_*`** (Dylan's originals, kept for reference). Those arrays came from an unregistered atlas and their region labels are wrong.

## Joining modalities
- Pupil index `i` and fMRI index `i` are the same person (both 07–20). In the old `lumreg_v1` arrays it was pupil `i + 2`. Join by subject id, not position.
- Both use the same window grid.

## Stimulus covariates (`g1_per_second_9games.csv`, one row per game × second)
- **OK as inputs and baselines:** `luminance`, `motion`, `time_s` (and `time_s / T`).
- **`game_remaining_s` leaks the target (found 2026-12-06).** It is the play-by-play game clock: all 197 of its changes fall exactly on a play second, so a model reading it can locate plays. Never use it as an input. Every "clock" baseline or "clock+" model built with `data.rep_time` (round-1 `clock`, `clock+feat3`; round-2 `clock+...`) is contaminated. A leak-free clock uses `time_s` and `time_s / T` only.
- **Never use as inputs, because they leak the target:** `wp_home`, `surprise_*`, `suspense`, play flags.

## Gotchas
- **Response lag:** pupil reacts about +1–6 s after an event; fMRI about +4–8 s. Shift the targets accordingly.
- **Overlapping windows leak** across random splits. Cross-validate leave-one-game-out (games 7 and 9 are negatives only, so pool predictions before computing metrics) or leave-one-subject-out.
- **Events cluster late in games,** and the pupil drifts upward late in clips. Always compare against a time-only baseline and a `motion` + `luminance` baseline.
- **Metrics:** AUPRC, event hit rate within ±N s, false alarms per minute. Not accuracy.
