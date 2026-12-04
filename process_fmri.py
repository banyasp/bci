import gc
import io
import os
import time
import nibabel as nib
import numpy as np
import pandas as pd
import requests
from nilearn import datasets, image, signal

S3_BASE = "https://s3.amazonaws.com/openneuro.org/ds003338"
TMP_DIR = "tmp_fmri"
PROC_DIR = os.path.join("data", "processed")
SUBJECTS = ["07", "08", "09", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20"]
RUNS = [1, 2, 3]
TR = 1.0
WINDOW_S = 5
STEP_S = 1
GAME_LENGTHS = {1: 374, 2: 411, 3: 442, 4: 413, 5: 376, 6: 329, 7: 346, 8: 453, 9: 354}


def build_combined_atlas():
    cort = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    sub = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
    cort_img = cort.maps if hasattr(cort.maps, "get_fdata") else nib.load(cort.maps)
    sub_img = sub.maps if hasattr(sub.maps, "get_fdata") else nib.load(sub.maps)
    sub_resampled = image.resample_to_img(sub_img, cort_img, interpolation="nearest")

    c_data = np.rint(cort_img.get_fdata()).astype(np.int32)
    s_data = np.rint(sub_resampled.get_fdata()).astype(np.int32)
    n_cort = len(cort.labels) - 1
    combined = c_data.copy()
    sub_mask = (combined == 0) & (s_data > 0)
    combined[sub_mask] = s_data[sub_mask] + n_cort

    roi_names = [f"cort_{lbl}" for lbl in cort.labels[1:]] + [f"sub_{lbl}" for lbl in sub.labels[1:]]
    return nib.Nifti1Image(combined, cort_img.affine, cort_img.header), roi_names


def download_with_retry(url, dst_path, retries=3):
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=(15, 30)) as r:
                r.raise_for_status()
                total_mb = int(r.headers.get("content-length", 0)) / 1e6
                got = 0
                with open(dst_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            got += len(chunk)
                            print(f"\r    Downloading: {got / 1e6:5.1f} / {total_mb:5.1f} MB", end="", flush=True)
            print("  OK", flush=True)
            return
        except Exception as e:
            print(f"\n    Retry {attempt}/{retries} after error: {e}", flush=True)
            if os.path.exists(dst_path):
                os.remove(dst_path)
            time.sleep(2)
    raise RuntimeError(f"Failed to download {url}")


def fast_extract_rois(nii_path, atlas_mni_img, n_rois, cached_grids):
    img = nib.load(nii_path)
    grid_key = (img.shape[:3], tuple(np.round(img.affine.ravel(), 3)))
    if grid_key not in cached_grids:
        ref_3d = image.index_img(img, 0)
        atlas_res = image.resample_to_img(atlas_mni_img, ref_3d, interpolation="nearest")
        labels_flat = np.rint(atlas_res.get_fdata()).astype(np.int32).ravel()
        roi_idx = [np.where(labels_flat == r)[0] for r in range(1, n_rois + 1)]
        cached_grids[grid_key] = roi_idx

    roi_idx = cached_grids[grid_key]
    data = img.get_fdata(dtype=np.float32)
    n_trs = data.shape[-1]
    flat_data = data.reshape(-1, n_trs)

    raw_ts = np.zeros((n_trs, n_rois), dtype=np.float64)
    for r, idx in enumerate(roi_idx):
        if len(idx) > 0:
            raw_ts[:, r] = flat_data[idx].mean(axis=0)

    del data, flat_data, img
    gc.collect()

    clean_ts = signal.clean(raw_ts, detrend=True, standardize="zscore_sample", high_pass=0.01, t_r=TR)
    return clean_ts.astype(np.float32)


def extract_window_features(roi_ts):
    n_sec, _ = roi_ts.shape
    t_vec = np.arange(WINDOW_S, dtype=np.float64)
    t_centered = t_vec - t_vec.mean()
    t_denom = np.sum(t_centered ** 2)
    feats = []
    for s in range(0, n_sec - WINDOW_S + 1, STEP_S):
        w = roi_ts[s : s + WINDOW_S]
        w_mean = w.mean(axis=0)
        w_slope = (t_centered[:, None] * (w - w_mean)).sum(axis=0) / t_denom
        feats.append(np.concatenate([w_mean, w_slope], axis=0))
    return np.array(feats, dtype=np.float32)


def main():
    os.makedirs(TMP_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)

    atlas_img, roi_names = build_combined_atlas()
    n_rois = len(roi_names)
    np.save(os.path.join(PROC_DIR, "fmri_roi_names.npy"), np.array(roi_names))

    cached_grids = {}
    n_subs = len(SUBJECTS)
    fmri_by_game = {g: np.zeros((n_subs, GAME_LENGTHS[g], n_rois), dtype=np.float32) for g in range(1, 10)}

    for s_idx, sub in enumerate(SUBJECTS):
        ckpt_path = os.path.join(TMP_DIR, f"ckpt_sub-{sub}.npz")
        if os.path.exists(ckpt_path):
            print(f"[{s_idx + 1}/{n_subs}] sub-{sub}: loaded from checkpoint.")
            saved = np.load(ckpt_path)
            for g in range(1, 10):
                fmri_by_game[g][s_idx] = saved[f"g{g}"]
            continue

        print(f"\n[{s_idx + 1}/{n_subs}] Processing sub-{sub}...")
        sub_games = {}
        for run in RUNS:
            ev_url = f"{S3_BASE}/sub-{sub}/ses-01/func/sub-{sub}_ses-01_task-view_run-0{run}_events.tsv"
            ev_txt = requests.get(ev_url, timeout=15).text
            ev_df = pd.read_csv(io.StringIO(ev_txt), sep="\t")

            nii_path = os.path.join(TMP_DIR, f"sub-{sub}_run-0{run}_bold.nii.gz")
            nii_url = f"{S3_BASE}/sub-{sub}/ses-01/func/sub-{sub}_ses-01_task-view_run-0{run}_bold.nii.gz"
            print(f"  run-0{run}:")
            download_with_retry(nii_url, nii_path)

            print("    Extracting 69 ROIs...", end=" ", flush=True)
            run_ts = fast_extract_rois(nii_path, atlas_img, n_rois, cached_grids)
            for _, row in ev_df.iterrows():
                game_id = int(row["trial_type"])
                onset_tr = int(round(float(row["onset"])))
                target_len = GAME_LENGTHS[game_id]
                clip_ts = run_ts[onset_tr : onset_tr + target_len]
                if len(clip_ts) < target_len:
                    clip_ts = np.pad(clip_ts, ((0, target_len - len(clip_ts)), (0, 0)), mode="edge")
                sub_games[f"g{game_id}"] = clip_ts
                fmri_by_game[game_id][s_idx] = clip_ts

            if os.path.exists(nii_path):
                os.remove(nii_path)
            print("done.")

        np.savez_compressed(ckpt_path, **sub_games)

    print("\n=== FMRI DELIVERABLES SUMMARY ===")
    rows = []
    for g in range(1, 10):
        arr_1hz = fmri_by_game[g]
        np.save(os.path.join(PROC_DIR, f"fmri_game{g}.npy"), arr_1hz)
        feat_arr = np.stack([extract_window_features(arr_1hz[s]) for s in range(n_subs)], axis=0)
        np.save(os.path.join(PROC_DIR, f"fmri_features_game{g}.npy"), feat_arr)
        rows.append({"game": g, "seconds": GAME_LENGTHS[g], "fmri_1hz": arr_1hz.shape, "fmri_feat": feat_arr.shape})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()