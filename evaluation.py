"""Score each patient's retained stack of axial slices, then average across patients."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from dataset import BraTSBinaryDataset, whole_tumor_mask


def score_patient(case_id: str, prediction: np.ndarray, labels: np.ndarray) -> dict:
    """Measure overlap on one 3D binary prediction and recall within each expert tissue label."""
    predicted = prediction.astype(bool, copy=False)
    tumor = whole_tumor_mask(labels)
    tp = int(np.count_nonzero(predicted & tumor))
    fp = int(np.count_nonzero(predicted & ~tumor))
    fn = int(np.count_nonzero(~predicted & tumor))

    # The original scoring rule adds epsilon on both sides, so an empty/empty
    # comparison scores 1. Keep its five-decimal patient records for aggregation.
    eps = 1e-6
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)

    subregion_recall = {}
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
    """Give each patient equal weight. Define the smaller tumors within this split."""
    summary = {}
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

    subregions = {}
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
    batch_size: int = 32,
    threshold: float = 0.5,
) -> dict:
    """Predict in 2D batches, threshold probabilities, and score one 3D stack at a time."""
    model.eval()
    total_loss = 0.0
    total_batches = 0
    per_patient = []

    for case_id in dataset.case_ids:
        images, labels = dataset.get_patient_volume(case_id)
        targets = torch.from_numpy(whole_tumor_mask(labels)).unsqueeze(1)
        predictions = []
        for start in range(0, len(images), batch_size):
            batch = slice(start, start + batch_size)
            logits = model(images[batch].to(device))
            total_loss += criterion(logits, targets[batch].float().to(device)).item()
            total_batches += 1
            predicted = torch.sigmoid(logits) >= threshold
            predictions.append(predicted.squeeze(1).cpu().numpy())

        volume = np.concatenate(predictions, axis=0)
        per_patient.append(score_patient(case_id, volume, labels))

    # Loss is averaged over inference batches. Overlap scores are averaged over patients.
    return {"loss": round(total_loss / max(total_batches, 1), 5), **summarize_patients(per_patient)}
