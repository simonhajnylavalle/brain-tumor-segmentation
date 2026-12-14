"""
Build a compact, self-contained Google Colab upload bundle for the RQ1 nnU-Net v2 benchmark.

ISOLATION NOTICE:
  This script lives inside `_nnunet_benchmark/` and is completely separate from the
  self-made U-Net codebase in the project root. It only READS `_datasets/`,
  `splits_150_seed42.json`, and `_runs/*/test_metrics.json`, and writes strictly
  inside `_nnunet_benchmark/colab_upload/`.

What goes into `colab_upload/brats_rq1_150cases.zip` (~0.73 GB):
  - `splits_150_seed42.json`          (exact 100 train / 25 val / 25 test patient IDs)
  - `custom_unet_rq1_reference.json`  (snapshot of your 3 self-made RQ1 test metrics for side-by-side tables)
  - `flair/<CASE_ID>.nii.gz`          (3D float32, 240x240x155, channel 0)
  - `t1gd/<CASE_ID>.nii.gz`           (3D float32, 240x240x155, channel 2)
  - `labels_binary/<CASE_ID>.nii.gz`  (3D uint8 {0, 1} whole-tumor mask for nnU-Net training)
  - `labels_multiclass/<CASE_ID>.nii.gz` (3D uint8 {0, 1, 2, 3} for the 25 test cases only, for subregion recall)

Run from anywhere:
  python3 _nnunet_benchmark/prepare_colab_bundle.py
"""

from __future__ import annotations

import gzip
import io
import json
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm import tqdm


BENCHMARK_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BENCHMARK_DIR.parent
DATA_ROOT = PROJECT_DIR / "_datasets"
SPLIT_FILE = PROJECT_DIR / "splits_150_seed42.json"
RUNS_DIR = PROJECT_DIR / "_runs"
OUTPUT_ZIP = BENCHMARK_DIR / "colab_upload" / "brats_rq1_150cases.zip"

# MSD BraTS channel indices: 0=FLAIR, 1=T1w, 2=T1gd, 3=T2w
FLAIR_CH = 0
T1GD_CH = 2

RQ1_CUSTOM_RUNS = {
    "t1gd": "t1gd_bce_dice",
    "flair": "flair_bce_dice",
    "flair_t1gd": "flair_t1gd_bce_dice",
}


def nifti_to_gz_bytes(data: np.ndarray, ref_img: nib.Nifti1Image, dtype: np.dtype) -> bytes:
    """Serialize a 3D NumPy array to .nii.gz bytes preserving exact 3D spatial header geometry."""
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(dtype)
    hdr.set_slope_inter(None, None)
    img_3d = nib.Nifti1Image(np.asarray(data, dtype=dtype), ref_img.affine, header=hdr)
    # Match sform/qform codes explicitly so SimpleITK sees identical origin/spacing/direction.
    sform, scode = ref_img.get_sform(coded=True)
    qform, qcode = ref_img.get_qform(coded=True)
    img_3d.set_sform(sform, code=int(scode))
    img_3d.set_qform(qform, code=int(qcode))

    raw_bytes = img_3d.to_bytes()
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6, mtime=0) as gz:
        gz.write(raw_bytes)
    return buf.getvalue()


def collect_custom_reference() -> dict:
    """Snapshot the 3 self-made RQ1 test metrics (read-only) so Colab can print live comparisons."""
    ref: dict = {}
    for key, run_folder in RQ1_CUSTOM_RUNS.items():
        metrics_path = RUNS_DIR / run_folder / "test_metrics.json"
        config_path = RUNS_DIR / run_folder / "config.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        ref[key] = {
            "run_name": run_folder,
            "modalities": config.get("modalities", []),
            "loss": config.get("loss", "bce_dice"),
            "epochs": config.get("epochs"),
            "trainable_params": config.get("trainable_params"),
            "training_seconds": metrics.get("training_seconds"),
            "dice_mean": metrics["dice_mean"],
            "dice_std": metrics["dice_std"],
            "iou_mean": metrics["iou_mean"],
            "iou_std": metrics["iou_std"],
            "precision_mean": metrics["precision_mean"],
            "recall_mean": metrics["recall_mean"],
            "small_tumor_dice": metrics["small_tumor_dice"],
            "large_tumor_dice": metrics["large_tumor_dice"],
            "median_tumor_voxels": metrics["median_tumor_voxels"],
            "subregion_recall_mean": metrics["subregion_recall_mean"],
            "per_patient": metrics["per_patient"],
        }
    return ref


def build_bundle() -> None:
    if not SPLIT_FILE.exists():
        sys.exit(f"Split file not found: {SPLIT_FILE}")
    if not (DATA_ROOT / "imagesTr").exists():
        sys.exit(f"Dataset imagesTr folder not found: {DATA_ROOT / 'imagesTr'}")

    splits = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    train_ids: list[str] = splits["train"]
    val_ids: list[str] = splits["val"]
    test_ids: list[str] = splits["test"]
    all_ids = sorted(set(train_ids) | set(val_ids) | set(test_ids))
    test_set = set(test_ids)

    assert len(train_ids) == 100 and len(val_ids) == 25 and len(test_ids) == 25, (
        f"Unexpected split sizes: {len(train_ids)}/{len(val_ids)}/{len(test_ids)}"
    )
    assert len(all_ids) == 150, f"Overlap detected in splits! Unique IDs: {len(all_ids)}"

    OUTPUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = OUTPUT_ZIP.with_suffix(".zip.tmp")

    custom_ref = collect_custom_reference()
    print(f"Preparing Colab bundle for {len(all_ids)} patients (100 train / 25 val / 25 test)...")
    print(f"Output: {OUTPUT_ZIP}")

    # ZIP_STORED avoids re-compressing already-gzipped .nii.gz files (10x faster pack & unpack).
    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("splits_150_seed42.json", json.dumps(splits, indent=2))
        zf.writestr("custom_unet_rq1_reference.json", json.dumps(custom_ref, indent=2))

        for case_id in tqdm(all_ids, desc="Packing 150 BraTS cases"):
            img_path = DATA_ROOT / "imagesTr" / f"{case_id}.nii.gz"
            lbl_path = DATA_ROOT / "labelsTr" / f"{case_id}.nii.gz"

            img_nii = nib.load(img_path)
            lbl_nii = nib.load(lbl_path)

            if img_nii.shape != (240, 240, 155, 4):
                raise ValueError(f"{case_id}: unexpected image shape {img_nii.shape}")
            if lbl_nii.shape != (240, 240, 155):
                raise ValueError(f"{case_id}: unexpected label shape {lbl_nii.shape}")
            if not np.allclose(img_nii.affine, lbl_nii.affine):
                raise ValueError(f"{case_id}: image and label affines differ")

            img_data = np.asarray(img_nii.dataobj, dtype=np.float32)
            lbl_data = np.asarray(lbl_nii.dataobj, dtype=np.uint8)

            flair_bytes = nifti_to_gz_bytes(img_data[..., FLAIR_CH], lbl_nii, np.float32)
            t1gd_bytes = nifti_to_gz_bytes(img_data[..., T1GD_CH], lbl_nii, np.float32)
            bin_lbl = (lbl_data > 0).astype(np.uint8)
            bin_lbl_bytes = nifti_to_gz_bytes(bin_lbl, lbl_nii, np.uint8)

            zf.writestr(f"flair/{case_id}.nii.gz", flair_bytes)
            zf.writestr(f"t1gd/{case_id}.nii.gz", t1gd_bytes)
            zf.writestr(f"labels_binary/{case_id}.nii.gz", bin_lbl_bytes)

            if case_id in test_set:
                # Preserve exact raw multiclass label file (0=bg, 1=edema, 2=non-enh, 3=enh)
                # for the 25 held-out test cases to compute subregion recalls identically.
                zf.write(lbl_path, arcname=f"labels_multiclass/{case_id}.nii.gz")

    tmp_zip.replace(OUTPUT_ZIP)
    size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"\nDone! Created {OUTPUT_ZIP} ({size_mb:.1f} MB)")
    print("Next step: upload this zip and `_nnunet_benchmark/nnunet_rq1_colab.ipynb` to Google Drive.")


if __name__ == "__main__":
    build_bundle()
