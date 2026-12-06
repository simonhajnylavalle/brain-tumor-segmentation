"""Score each patient's retained stack of axial slices, then average across patients."""

import numpy as np
import torch
from torch import nn

from dataset import BraTSBinaryDataset, whole_tumor_mask


def score_patient(case_id: str, prediction: np.ndarray, labels: np.ndarray) -> dict:
    """Measure 3D overlap on one binary prediction and recall within each expert tissue label."""
    predicted = prediction.astype(bool, copy=False)
    tumor = whole_tumor_mask(labels)
    tp = int(np.count_nonzero(predicted & tumor))
    fp = int(np.count_nonzero(predicted & ~tumor))
    fn = int(np.count_nonzero(~predicted & tumor))

    # Small epsilon avoids 0/0 if a patient has zero tumor or zero predicted tumor.
    eps = 1e-6
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)

    subregion_recall: dict[str, float | None] = {}
    for label, name in [(1, "edema"), (2, "non_enhancing"), (3, "enhancing")]:
        region = labels == label
        size = int(np.count_nonzero(region))
        subregion_recall[name] = int(np.count_nonzero(predicted & region)) / size if size else None

    return {
        "case_id": case_id,
        "tumor_voxels": tp + fn,
        "dice": round(dice, 5),
        "iou": round(iou, 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "subregion_recall": subregion_recall,
    }


def summarize_patients(per_patient: list[dict]) -> dict:
    """Give each patient equal weight and split small vs. large tumors at the cohort median."""
    summary: dict = {}
    for metric in ("dice", "iou", "precision", "recall"):
        values = [patient[metric] for patient in per_patient]
        summary[f"{metric}_mean"] = round(float(np.mean(values)), 5)
        summary[f"{metric}_std"] = round(float(np.std(values)), 5)

    median_size = float(np.median([p["tumor_voxels"] for p in per_patient]))
    small = [p["dice"] for p in per_patient if p["tumor_voxels"] <= median_size]
    large = [p["dice"] for p in per_patient if p["tumor_voxels"] > median_size]
    summary["small_tumor_dice"] = round(float(np.mean(small)), 5) if small else None
    summary["large_tumor_dice"] = round(float(np.mean(large)), 5) if large else None
    summary["median_tumor_voxels"] = median_size

    subregions: dict[str, float] = {}
    for name in ("edema", "non_enhancing", "enhancing"):
        recalls = [p["subregion_recall"][name] for p in per_patient]
        present = [r for r in recalls if r is not None]
        if present:
            subregions[name] = round(float(np.mean(present)), 5)
    summary["subregion_recall_mean"] = subregions

    ranked = sorted(per_patient, key=lambda p: p["dice"])
    summary["worst_3"] = ranked[:3]
    summary["best_3"] = ranked[-3:][::-1]
    summary["per_patient"] = per_patient
    return summary


@torch.no_grad()
def evaluate_patients(
    model: nn.Module,
    dataset: BraTSBinaryDataset,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    """Predict all retained slices of each patient, threshold probabilities, and score in 3D."""
    # model.eval() uses running BatchNorm stats and disables Dropout2d;
    # @torch.no_grad() disables gradient tracking to save memory and compute.
    model.eval()
    patient_losses: list[float] = []
    per_patient: list[dict] = []

    for case_id in dataset.case_ids:
        images, labels = dataset.get_patient_volume(case_id)
        targets = torch.from_numpy(whole_tumor_mask(labels)).unsqueeze(1).float()

        logits = model(images.to(device))
        patient_losses.append(criterion(logits, targets.to(device)).item())

        predicted = (torch.sigmoid(logits) >= threshold).squeeze(1).cpu().numpy()
        per_patient.append(score_patient(case_id, predicted, labels))

    # Both loss and overlap metrics are computed per patient and averaged equally across patients.
    return {
        "loss": round(float(np.mean(patient_losses)), 5),
        **summarize_patients(per_patient),
    }
