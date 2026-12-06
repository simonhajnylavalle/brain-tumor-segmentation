"""Train, validate, and test one BraTS experiment. Edit the settings below, then run python3 train.py."""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import BraTSBinaryDataset, get_patient_splits, parse_modalities
from evaluation import evaluate_patients
from losses import get_loss_fn
from unet import UNet
from visualize import save_training_curves


# Run settings. RQ1 varies MODALITIES. RQ2 varies LOSS.
MODALITIES = ("flair", "t1gd")  # Available channels: flair, t1w, t1gd, t2w
LOSS = "bce_dice"               # bce, dice, or bce_dice
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

# Patients and preprocessing
DATA_ROOT = "Task01_BrainTumour"
TRAIN_COUNT = 100
VAL_COUNT = 25
TEST_COUNT = 25
SEED = 42
SLICE_RANGE = (30, 125)  # First axial index included, last index excluded
IMAGE_SIZE = 128
AUGMENT = True
USE_CACHE = True

# Model and output
FEATURES = (16, 32, 64, 128)  # Encoder channels at each resolution
DROPOUT = 0.1
THRESHOLD = 0.5
RUN_NAME = None  # Defaults to <modalities>__<loss> under runs/

PROJECT_DIR = Path(__file__).resolve().parent


def select_device() -> torch.device:
    """Use Apple Silicon GPU (MPS) if available, else NVIDIA CUDA, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_data_root(folder: str | Path) -> Path:
    """Locate the dataset folder directly inside the project or under data/."""
    path = PROJECT_DIR / folder
    alternate = PROJECT_DIR / "data" / folder
    if not path.exists() and alternate.exists():
        return alternate
    return path


def train_one_epoch(model, train_loader, criterion, optimizer, device) -> float:
    """Learn from shuffled 2D slices by comparing each output logit with its binary target."""
    model.train()
    total_loss = 0.0
    batches = tqdm(train_loader, desc="Training slices", leave=False)
    for images, masks in batches:
        optimizer.zero_grad()
        logits = model(images.to(device))
        loss = criterion(logits, masks.to(device))
        loss.backward()
        optimizer.step()

        batch_loss = loss.item()
        total_loss += batch_loss
        batches.set_postfix(loss=f"{batch_loss:.4f}")
    return total_loss / len(train_loader)


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = select_device()
    data_root = resolve_data_root(DATA_ROOT)
    num_cases = TRAIN_COUNT + VAL_COUNT + TEST_COUNT

    mod_indices, mod_names = parse_modalities(MODALITIES)
    mod_slug = "_".join(m.lower() for m in mod_names)
    run_name = RUN_NAME or f"{mod_slug}__{LOSS}"
    run_dir = PROJECT_DIR / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = None
    if USE_CACHE:
        first_z, stop_z = SLICE_RANGE
        cache_dir = PROJECT_DIR / f".cache_{IMAGE_SIZE}_z{first_z}_{stop_z}"

    # Every comparison uses the same patient-level split to prevent slice leakage.
    splits = get_patient_splits(
        root_dir=data_root,
        num_cases=num_cases,
        train_count=TRAIN_COUNT,
        val_count=VAL_COUNT,
        test_count=TEST_COUNT,
        seed=SEED,
    )

    print(f"=== Run: {run_name} ===")
    print(f"Device: {device} | Modalities: {mod_names} | Loss: {LOSS} | Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Patient split: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")

    # Only training slices receive random flips and intensity jitter.
    dataset_settings = dict(
        root_dir=data_root,
        modalities=MODALITIES,
        slice_range=SLICE_RANGE,
        image_size=IMAGE_SIZE,
        cache_dir=cache_dir,
    )
    train_ds = BraTSBinaryDataset(case_ids=splits["train"], augment=AUGMENT, **dataset_settings)
    val_ds = BraTSBinaryDataset(case_ids=splits["val"], augment=False, **dataset_settings)
    test_ds = BraTSBinaryDataset(case_ids=splits["test"], augment=False, **dataset_settings)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # RQ1 sets the input channels. RQ2 sets the loss on the output logits.
    model = UNet(
        in_channels=len(mod_indices),
        out_channels=1,
        features=FEATURES,
        dropout=DROPOUT,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = get_loss_fn(LOSS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    config = {
        "run_name": run_name,
        "device": str(device),
        "data_root": str(data_root),
        "use_cache": USE_CACHE,
        "modalities": mod_names,
        "modality_indices": mod_indices,
        "loss": LOSS,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "image_size": IMAGE_SIZE,
        "features": list(FEATURES),
        "dropout": DROPOUT,
        "trainable_params": total_params,
        "slice_range": list(SLICE_RANGE),
        "num_cases": num_cases,
        "split_counts": {"train": TRAIN_COUNT, "val": VAL_COUNT, "test": TEST_COUNT},
        "seed": SEED,
        "threshold": THRESHOLD,
        "augment": AUGMENT,
    }
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"Model: Compact UNet {FEATURES} ({total_params:,} params) | Train slices: {len(train_ds):,}")

    # Learn from slices. Select the checkpoint by mean patient-level validation Dice.
    best_val_dice = -1.0
    history: list[dict] = []
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        # Record the learning rate used during this epoch before stepping the schedule.
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # Patient-level 3D validation
        val_res = evaluate_patients(model, val_ds, criterion, device, threshold=THRESHOLD)

        record = {
            "epoch": epoch,
            "lr": round(current_lr, 6),
            "train_loss": round(train_loss, 5),
            "val_loss": val_res["loss"],
            "val_dice": val_res["dice_mean"],
            "val_iou": val_res["iou_mean"],
            "val_precision": val_res["precision_mean"],
            "val_recall": val_res["recall_mean"],
        }
        history.append(record)

        marker = ""
        if val_res["dice_mean"] > best_val_dice:
            best_val_dice = val_res["dice_mean"]
            torch.save(model.state_dict(), run_dir / "best_model.pt")
            marker = "  <-- best"

        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_res['loss']:.4f} | "
            f"val_dice={val_res['dice_mean']:.4f} | val_prec={val_res['precision_mean']:.4f} | "
            f"val_rec={val_res['recall_mean']:.4f}{marker}"
        )

    elapsed = time.time() - start_time
    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    save_training_curves(
        history,
        run_dir / "curves.png",
        title=f"{run_name} ({'+'.join(mod_names)} | {LOSS})",
    )

    # Score the selected checkpoint once on the held-out test patients.
    print("\nEvaluating best checkpoint on held-out TEST set...")
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True))
    test_res = evaluate_patients(model, test_ds, criterion, device, threshold=THRESHOLD)
    test_res["training_seconds"] = round(elapsed, 1)
    test_res["best_val_dice"] = round(best_val_dice, 5)

    with open(run_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_res, f, indent=2)

    small_str = f"{test_res['small_tumor_dice']:.4f}" if test_res["small_tumor_dice"] is not None else "N/A"
    large_str = f"{test_res['large_tumor_dice']:.4f}" if test_res["large_tumor_dice"] is not None else "N/A"
    print(
        f"\nTEST SUMMARY ({run_name}) — {len(splits['test'])} patients ({elapsed:.1f}s total):\n"
        f"  3D Dice:      {test_res['dice_mean']:.4f} ± {test_res['dice_std']:.4f}\n"
        f"  3D IoU:       {test_res['iou_mean']:.4f} ± {test_res['iou_std']:.4f}\n"
        f"  Precision:    {test_res['precision_mean']:.4f} ± {test_res['precision_std']:.4f}\n"
        f"  Recall:       {test_res['recall_mean']:.4f} ± {test_res['recall_std']:.4f}\n"
        f"  Small Tumors: {small_str} | Large Tumors: {large_str}\n"
        f"  Sub-region Recall: {test_res['subregion_recall_mean']}\n"
        f"  Saved outputs -> {run_dir}"
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit("Edit the run settings at the top of train.py, then run python3 train.py without arguments.")
    main()
