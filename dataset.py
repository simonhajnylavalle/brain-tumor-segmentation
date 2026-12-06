"""Load and preprocess BraTS MRI scans, then construct 2D slice examples for whole-tumor segmentation."""

import json
import random
from collections.abc import Sequence
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from cache import PatientSliceReader, prepare_cache


def normalize_volume_brain_only(vol_4d: np.ndarray) -> np.ndarray:
    """Standardize each modality using its positive (in-brain) voxels across the full 3D scan."""
    normalized = np.zeros_like(vol_4d, dtype=np.float32)
    for channel in range(vol_4d.shape[-1]):
        intensities = vol_4d[..., channel]
        # Raw BraTS scans are skull-stripped, so background is 0 and brain tissue is > 0.
        brain = intensities > 0
        if brain.any():
            values = intensities[brain]
            normalized[brain, channel] = (values - values.mean()) / (values.std() + 1e-8)
    return normalized


def preprocess_patient(
    image: np.ndarray,
    labels: np.ndarray,
    slice_range: tuple[int, int] = (30, 125),
    image_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Return MRI (slice, modality, H, W) and integer labels (slice, H, W).

    Raw MSD images have shape (240, 240, 155, 4) = (X, Y, Z, modality) and labels
    have shape (240, 240, 155) = (X, Y, Z). Retaining slices 30..124 and resizing
    each plane from 240 x 240 to 128 x 128 produces image shape (95, 4, 128, 128).
    The upper Z bound is exclusive; slice 0 in the output corresponds to first_z.
    """
    image = normalize_volume_brain_only(image)

    first_z, stop_z = slice_range
    # Move axial slice first and modality second: (X, Y, Z, C) -> (Z, C, X, Y).
    # .copy() makes the slice stack contiguous in memory and releases the full 155-slice scan.
    image = image[:, :, first_z:stop_z, :].transpose(2, 3, 0, 1).copy()
    labels = labels[:, :, first_z:stop_z].transpose(2, 0, 1).copy()

    size = (image_size, image_size)
    if image.shape[-2:] == size:
        return image, labels

    # Bilinear interpolation blends continuous MRI intensities between neighboring pixels.
    resized_image = F.interpolate(
        torch.from_numpy(image), size=size, mode="bilinear", align_corners=False
    )

    # Nearest-neighbor preserves discrete integer tissue classes (0, 1, 2, 3).
    # F.interpolate expects 4D tensors (N, C, H, W), so we temporarily add a channel axis.
    label_tensor = torch.from_numpy(labels).unsqueeze(1).float()
    resized_labels = F.interpolate(label_tensor, size=size, mode="nearest").squeeze(1)
    return resized_image.numpy(), resized_labels.numpy().astype(np.uint8)


def load_patient_nifti(
    root_dir: Path,
    case_id: str,
    slice_range: tuple[int, int] = (30, 125),
    image_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one patient's raw NIfTI image and label pair, then apply preprocess_patient."""
    image = nib.load(root_dir / "imagesTr" / f"{case_id}.nii.gz")
    labels = nib.load(root_dir / "labelsTr" / f"{case_id}.nii.gz")
    return preprocess_patient(
        np.asarray(image.dataobj, dtype=np.float32),
        np.asarray(labels.dataobj, dtype=np.uint8),
        slice_range,
        image_size,
    )


# Position in this tuple is the MRI channel index in Task01_BrainTumour.
MODALITY_NAMES = ("FLAIR", "T1w", "T1gd", "T2w")
MODALITY_MAP = {name.lower(): index for index, name in enumerate(MODALITY_NAMES)}


def parse_modalities(modalities: Sequence[str]) -> tuple[list[int], list[str]]:
    """Convert modality names (e.g. ['flair', 't1gd']) to channel indices and canonical labels."""
    if not modalities:
        raise ValueError("Specify at least one modality (e.g. 'flair', 't1gd').")
    indices: list[int] = []
    names: list[str] = []
    for mod in modalities:
        key = mod.strip().lower()
        if key not in MODALITY_MAP:
            valid = ", ".join(sorted(MODALITY_MAP.keys()))
            raise ValueError(f"Unknown modality '{mod}'. Valid options: {valid}")
        idx = MODALITY_MAP[key]
        if idx not in indices:
            indices.append(idx)
            names.append(MODALITY_NAMES[idx])
    return indices, names


def whole_tumor_mask(labels: np.ndarray) -> np.ndarray:
    """Classes 1 (edema), 2 (non-enhancing tumor), and 3 (enhancing tumor) form whole tumor."""
    return labels > 0


class BraTSBinaryDataset(Dataset):
    """Index retained axial slices consecutively across all patients in case_ids."""

    def __init__(
        self,
        root_dir: str | Path,
        case_ids: Sequence[str],
        modalities: Sequence[str] = ("flair", "t1gd"),
        slice_range: tuple[int, int] = (30, 125),
        image_size: int = 128,
        cache_dir: str | Path | None = None,
        augment: bool = False,
    ):
        self.root_dir = Path(root_dir)
        self.case_ids = list(case_ids)
        self.modality_indices, self.modality_names = parse_modalities(modalities)
        self.slice_start, self.slice_end = slice_range
        self.slices_per_volume = self.slice_end - self.slice_start
        self.image_size = image_size
        self.augment = augment

        def load_patient(case_id: str) -> tuple[np.ndarray, np.ndarray]:
            return load_patient_nifti(self.root_dir, case_id, slice_range, image_size)

        self.cache_dir = None
        if cache_dir is not None:
            self.cache_dir = prepare_cache(self.case_ids, cache_dir, load_patient)
        self._slice_reader = PatientSliceReader(self.cache_dir, load_patient)

    def __len__(self) -> int:
        return len(self.case_ids) * self.slices_per_volume

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one float32 image (channels, H, W) and binary mask (1, H, W)."""
        patient_index = idx // self.slices_per_volume
        slice_index = idx % self.slices_per_volume
        images, labels = self._slice_reader.read(self.case_ids[patient_index])

        selected = np.array(images[slice_index, self.modality_indices], dtype=np.float32)
        image = torch.from_numpy(selected)
        mask = torch.from_numpy(whole_tumor_mask(labels[slice_index])).unsqueeze(0).float()
        if self.augment:
            image, mask = self._augment_pair(image, mask)
        return image, mask

    def get_patient_volume(self, case_id: str) -> tuple[torch.Tensor, np.ndarray]:
        """Return all retained slices and original integer tissue labels for one patient."""
        images, labels = self._slice_reader.read(case_id)
        selected = np.array(images[:, self.modality_indices], dtype=np.float32)
        return torch.from_numpy(selected), np.array(labels, dtype=np.uint8)

    @staticmethod
    def _augment_pair(
        img: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flip image and mask together along either axial axis, then jitter brain intensities."""
        if torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[2])
            mask = torch.flip(mask, dims=[2])
        if torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[1])
            mask = torch.flip(mask, dims=[1])
        if torch.rand(1).item() < 0.5:
            # Mild per-channel scale (0.9..1.1) and shift (-0.1..0.1) on brain pixels only.
            # After Z-scoring, roughly half of brain pixels are negative, so we check != 0 (not > 0).
            scale = 1.0 + (torch.rand(img.shape[0], 1, 1) * 0.2 - 0.1)
            shift = torch.rand(img.shape[0], 1, 1) * 0.2 - 0.1
            brain = img != 0
            img = torch.where(brain, img * scale + shift, img)
        return img, mask


def get_patient_splits(
    root_dir: str | Path,
    num_cases: int = 150,
    train_count: int = 100,
    val_count: int = 25,
    test_count: int = 25,
    seed: int = 42,
    split_file: str | Path | None = None,
) -> dict[str, list[str]]:
    """Create or load a fixed, deterministic patient-level train / val / test split.

    Always splits by patient ID (never by slice) to prevent data leakage across splits.
    """
    if train_count + val_count + test_count != num_cases:
        raise ValueError(
            f"train_count ({train_count}) + val_count ({val_count}) + "
            f"test_count ({test_count}) must equal num_cases ({num_cases})."
        )

    root_dir = Path(root_dir)
    if split_file is None:
        split_file = Path(__file__).resolve().parent / f"splits_{num_cases}_seed{seed}.json"
    split_file = Path(split_file)

    if split_file.exists():
        with open(split_file, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if (
            len(saved.get("train", [])) == train_count
            and len(saved.get("val", [])) == val_count
            and len(saved.get("test", [])) == test_count
        ):
            return {k: saved[k] for k in ("train", "val", "test")}

    dataset_json = root_dir / "dataset.json"
    if not dataset_json.exists():
        raise FileNotFoundError(f"Could not find {dataset_json}.")

    with open(dataset_json, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Collect valid patient IDs in sorted order for OS-independent reproducibility
    all_cases: list[str] = []
    for item in meta["training"]:
        img_path = root_dir / item["image"].lstrip("./")
        lbl_path = root_dir / item["label"].lstrip("./")
        if img_path.exists() and lbl_path.exists():
            case_id = img_path.name.replace(".nii.gz", "")
            all_cases.append(case_id)
    all_cases.sort()

    if num_cases > len(all_cases):
        raise ValueError(f"Requested {num_cases} cases, but only {len(all_cases)} exist.")

    rng = random.Random(seed)
    rng.shuffle(all_cases)
    selected = all_cases[:num_cases]

    splits = {
        "train": sorted(selected[:train_count]),
        "val": sorted(selected[train_count : train_count + val_count]),
        "test": sorted(selected[train_count + val_count :]),
    }

    payload = {
        "seed": seed,
        "num_cases": num_cases,
        "counts": {"train": train_count, "val": val_count, "test": test_count},
        **splits,
    }
    with open(split_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return splits
