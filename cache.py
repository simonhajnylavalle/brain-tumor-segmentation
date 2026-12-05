"""Load NIfTI pairs and reuse preprocessed patient volumes across slices and runs."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Sequence

import nibabel as nib
import numpy as np
from tqdm import tqdm


PROJECT_DIR = Path(__file__).resolve().parent


def data_path(folder: str | Path = "Task01_BrainTumour") -> Path:
    """Find a dataset in the project directory or its data/ subdirectory."""
    path = PROJECT_DIR / folder
    alternate = PROJECT_DIR / "data" / folder
    if not path.exists() and alternate.exists():
        return alternate
    return path


def read_patient(
    root_dir: Path, case_id: str, slice_range: tuple[int, int], image_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Read the two source volumes and apply the same transform used to build the cache."""
    from dataset import preprocess_patient

    image = nib.load(root_dir / "imagesTr" / f"{case_id}.nii.gz")
    labels = nib.load(root_dir / "labelsTr" / f"{case_id}.nii.gz")
    return preprocess_patient(
        np.asarray(image.dataobj, dtype=np.float32),
        np.asarray(labels.dataobj, dtype=np.uint8),
        slice_range,
        image_size,
    )


def _save_array(path: Path, array: np.ndarray) -> None:
    # Readers only see the final filename once the whole array is on disk.
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            np.save(tmp, array)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def prepare_cache(
    root_dir: str | Path,
    case_ids: Sequence[str],
    cache_dir: str | Path,
    slice_range: tuple[int, int] = (30, 125),
    image_size: int = 128,
) -> Path:
    """Store all four modalities as float16 and original class labels as uint8."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        case_id for case_id in case_ids
        if not (cache_dir / f"{case_id}_img.npy").exists()
        or not (cache_dir / f"{case_id}_lbl.npy").exists()
    ]
    for case_id in tqdm(missing, desc="Caching NIfTI -> .npy", disable=not missing):
        image, labels = read_patient(Path(root_dir), case_id, slice_range, image_size)
        _save_array(cache_dir / f"{case_id}_img.npy", image.astype(np.float16))
        _save_array(cache_dir / f"{case_id}_lbl.npy", labels)
    return cache_dir


class PatientSliceReader:
    """Retrieve a patient's stack of preprocessed MRI slices and matching tissue labels."""

    def __init__(self, root_dir: Path, cache_dir: Path | None, slice_range: tuple[int, int], image_size: int):
        self.root_dir = root_dir
        self.cache_dir = cache_dir
        self.slice_range = slice_range
        self.image_size = image_size
        self._arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def read(self, case_id: str) -> tuple[np.ndarray, np.ndarray]:
        if self.cache_dir is None:
            return read_patient(self.root_dir, case_id, self.slice_range, self.image_size)
        if case_id not in self._arrays:
            self._arrays[case_id] = (
                np.load(self.cache_dir / f"{case_id}_img.npy", mmap_mode="r"),
                np.load(self.cache_dir / f"{case_id}_lbl.npy", mmap_mode="r"),
            )
        return self._arrays[case_id]
