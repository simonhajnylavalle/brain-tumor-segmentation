"""Save preprocessed patient volumes as .npy files and read them back across epochs."""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from tqdm import tqdm

# A function that takes a patient ID (e.g. "BRATS_001") and returns (image, labels).
PatientLoader = Callable[[str], tuple[np.ndarray, np.ndarray]]


def prepare_cache(
    case_ids: Sequence[str],
    cache_dir: str | Path,
    load_patient: PatientLoader,
) -> Path:
    """Preprocess any uncached patients once and save float32 MRI stacks and uint8 labels."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    missing = [
        case_id
        for case_id in case_ids
        if not (cache_dir / f"{case_id}_img.npy").exists()
        or not (cache_dir / f"{case_id}_lbl.npy").exists()
    ]
    for case_id in tqdm(missing, desc="Caching NIfTI -> .npy", disable=not missing):
        image, labels = load_patient(case_id)
        np.save(cache_dir / f"{case_id}_img.npy", image.astype(np.float32, copy=False))
        np.save(cache_dir / f"{case_id}_lbl.npy", labels.astype(np.uint8, copy=False))
    return cache_dir


class PatientSliceReader:
    """Read preprocessed patient stacks via memory-mapped .npy files (or directly if uncached)."""

    def __init__(self, cache_dir: Path | None, load_patient: PatientLoader):
        self.cache_dir = cache_dir
        self.load_patient = load_patient
        self._mmaps: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def read(self, case_id: str) -> tuple[np.ndarray, np.ndarray]:
        if self.cache_dir is None:
            # Slow path: without a disk cache, each slice lookup reloads and preprocesses the full NIfTI.
            return self.load_patient(case_id)
        if case_id not in self._mmaps:
            # mmap_mode="r" lets NumPy read individual slices off disk without loading all 95 slices into RAM.
            self._mmaps[case_id] = (
                np.load(self.cache_dir / f"{case_id}_img.npy", mmap_mode="r"),
                np.load(self.cache_dir / f"{case_id}_lbl.npy", mmap_mode="r"),
            )
        return self._mmaps[case_id]
