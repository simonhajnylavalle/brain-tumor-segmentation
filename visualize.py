"""
Visualization & Editorial Figure Suite for BraTS Binary U-Net Experiments.

Four subcommands:
  1. Generate five optional diagnostic plots in _exports/gallery/:
       python3 visualize.py gallery

  2. Explore a raw NIfTI patient (interactive slice slider, or --save PNG):
       python3 visualize.py explore --case BRATS_001
       python3 visualize.py explore --case BRATS_001 --save brats_001.png

  3. Visualize a trained run on held-out test patients (Best / Median / Worst):
       python3 visualize.py predict --run _runs/flair_t1gd_bce_dice --save pred_grid.png

  4. Compare multiple experiment runs (prints benchmark table + side-by-side figure):
       python3 visualize.py compare \
         --runs _runs/flair_bce_dice _runs/t1gd_bce_dice _runs/flair_t1gd_bce_dice \
         --save rq1_modalities.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from dataset import BraTSBinaryDataset, get_patient_splits
from unet import UNet

PROJECT_DIR = Path(__file__).resolve().parent

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


def data_path(folder: str | Path = "_datasets") -> Path:
    """Locate the dataset in the project directory or its data/ subdirectory."""
    path = PROJECT_DIR / folder
    alternate = PROJECT_DIR / "data" / folder
    if not path.exists() and alternate.exists():
        return alternate
    return path


def _load_state_dict_compat(model: UNet, checkpoint_path: Path, device: torch.device) -> None:
    """Load UNet weights, remapping legacy interleaved `ups.*` keys if present."""
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if any(k.startswith("ups.") for k in state):
        remapped = {}
        for key, value in state.items():
            if key.startswith("ups."):
                _, idx_str, rest = key.split(".", 2)
                idx = int(idx_str)
                prefix = "upconvs" if idx % 2 == 0 else "decoders"
                remapped[f"{prefix}.{idx // 2}.{rest}"] = value
            else:
                remapped[key] = value
        state = remapped
    model.load_state_dict(state)

# Editorial palette — warm archival paper, deep ink, restrained semantic hues
PAPER = "#FAF9F6"
SURFACE = "#F1EFE9"
INK = "#161A1E"
INK_MUTED = "#5A6570"
INK_FAINT = "#8E98A3"
RULE = "#DDD9CE"
SCAN_BG = "#0B0D10"

# Locked semantic hues across all figures:
#   Slate = T1gd alone / BCE baseline
#   Teal  = FLAIR alone
#   Cobalt = FLAIR + T1gd · BCE+Dice (shared RQ1/RQ2 anchor)
#   Emerald = Soft Dice (best overall) & True Positives / gains / edema
#   Coral = False Positives / drops / enhancing rim
#   Ochre = False Negatives / non-enhancing core
C_SLATE = "#7F8B96"
C_TEAL = "#1C7C8C"
C_COBALT = "#1E477A"
C_EMERALD = "#1F7A5C"
C_CORAL = "#C84B3C"
C_OCHRE = "#D49522"
C_ICE = "#5AC8F5"

# Multi-class BraTS colormap (0=transparent, 1=edema, 2=non-enhancing, 3=enhancing)
MULTICLASS_CMAP = ListedColormap(
    [
        (0.0, 0.0, 0.0, 0.0),
        (0.16, 0.62, 0.47, 0.46),
        (0.85, 0.62, 0.16, 0.62),
        (0.82, 0.30, 0.24, 0.66),
    ]
)

# Error-map colormap (0=TN transparent, 1=TP emerald, 2=FP coral, 3=FN ochre)
ERROR_CMAP = ListedColormap(
    [
        (0.0, 0.0, 0.0, 0.0),
        (0.16, 0.65, 0.48, 0.50),  # TP
        (0.84, 0.29, 0.23, 0.68),  # FP
        (0.88, 0.63, 0.14, 0.72),  # FN
    ]
)

# Binary mask overlay colormap (0=transparent, 1=ice cyan)
BINARY_CMAP = ListedColormap([(0.0, 0.0, 0.0, 0.0), (0.35, 0.78, 0.96, 0.48)])


def _apply_editorial_rc() -> None:
    """Configure crisp Swiss-editorial typography and minimal axes defaults."""
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "axes.facecolor": PAPER,
            "figure.facecolor": PAPER,
            "axes.edgecolor": RULE,
            "axes.linewidth": 0.8,
            "text.color": INK,
            "axes.labelcolor": INK_MUTED,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "grid.color": RULE,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": PAPER,
            "savefig.edgecolor": PAPER,
        }
    )


def save_training_curves(history: list[dict], out_path: Path, title: str) -> None:
    """Save a crisp 2-panel editorial figure of Train/Val Loss and Val Dice/Recall/Precision."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _apply_editorial_rc()
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_dice = [h["val_dice"] for h in history]
    val_recall = [h["val_recall"] for h in history]
    val_prec = [h["val_precision"] for h in history]
    best_idx = int(np.argmax(val_dice))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), facecolor=PAPER)

    ax1.plot(epochs, train_loss, color=C_COBALT, lw=2.0, marker="o", ms=3.5, label="Train loss")
    ax1.plot(epochs, val_loss, color=C_CORAL, lw=1.8, linestyle="--", marker="s", ms=3.2, label="Val loss")
    ax1.set_title("Loss per Epoch", loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8)
    ax1.set_xlabel("Epoch", fontsize=9)
    ax1.set_ylabel("Loss", fontsize=9)
    ax1.set_xticks(epochs[::2] if len(epochs) > 10 else epochs)
    ax1.grid(axis="y", alpha=0.8)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax2.plot(epochs, val_dice, color=C_COBALT, lw=2.3, marker="o", ms=3.8, label="3D Dice")
    ax2.plot(epochs, val_recall, color=C_EMERALD, lw=1.5, linestyle="--", label="Recall")
    ax2.plot(epochs, val_prec, color=C_SLATE, lw=1.5, linestyle=":", label="Precision")
    ax2.scatter(
        [epochs[best_idx]],
        [val_dice[best_idx]],
        s=75,
        facecolor=PAPER,
        edgecolor=C_COBALT,
        linewidth=2.0,
        zorder=5,
    )
    ax2.annotate(
        f"Best ep {epochs[best_idx]} ({val_dice[best_idx]:.3f})",
        xy=(epochs[best_idx], val_dice[best_idx]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        fontweight="bold",
        color=C_COBALT,
    )
    ax2.set_title("Validation Patient-Level Metrics", loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8)
    ax2.set_xlabel("Epoch", fontsize=9)
    ax2.set_ylabel("Score", fontsize=9)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xticks(epochs[::2] if len(epochs) > 10 else epochs)
    ax2.grid(axis="y", alpha=0.8)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.suptitle(title, x=0.04, ha="left", fontsize=12, fontweight="bold", color=INK, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


def _contrast_window(sl: np.ndarray) -> tuple[float, float]:
    """Compute robust 1st-99.5th percentile display limits over non-zero pixels."""
    nz = sl[sl != 0]
    if nz.size == 0:
        return 0.0, 1.0
    vmin, vmax = np.percentile(nz, [1, 99.5])
    if vmax <= vmin:
        return float(nz.min()), float(nz.max()) + 1e-5
    return float(vmin), float(vmax)


def _prep_display(sl: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Contrast-stretch a 2D MRI slice while keeping empty background (0.0) black."""
    vmin, vmax = _contrast_window(sl)
    disp = np.where(sl == 0, vmin, sl)
    return disp, vmin, vmax


def _error_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Encode binary prediction vs ground truth into {0:TN, 1:TP, 2:FP, 3:FN}."""
    emap = np.zeros_like(gt, dtype=np.uint8)
    emap[(pred == 1) & (gt == 1)] = 1  # True Positive
    emap[(pred == 1) & (gt == 0)] = 2  # False Positive
    emap[(pred == 0) & (gt == 1)] = 3  # False Negative
    return emap


def _load_run(run_dir: Path, data_root: Path, device: torch.device):
    """Reload model, config, test metrics, and test dataset for a completed run."""
    with open(run_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(run_dir / "test_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    splits = get_patient_splits(
        root_dir=data_root,
        num_cases=cfg["num_cases"],
        train_count=cfg["split_counts"]["train"],
        val_count=cfg["split_counts"]["val"],
        test_count=cfg["split_counts"]["test"],
        seed=cfg["seed"],
    )

    slice_range = tuple(cfg["slice_range"])
    cache_dir = PROJECT_DIR / f".cache_{cfg['image_size']}_z{slice_range[0]}_{slice_range[1]}"
    if not cache_dir.exists():
        cache_dir = None

    test_ds = BraTSBinaryDataset(
        root_dir=data_root,
        case_ids=splits["test"],
        modalities=cfg["modalities"],
        slice_range=slice_range,
        image_size=cfg["image_size"],
        cache_dir=cache_dir,
        augment=False,
    )

    model = UNet(
        in_channels=len(cfg["modalities"]),
        out_channels=1,
        features=tuple(cfg["features"]),
        dropout=cfg.get("dropout", 0.0),
    ).to(device)
    _load_state_dict_compat(model, run_dir / "best_model.pt", device)
    model.eval()
    return model, cfg, metrics, test_ds


@torch.no_grad()
def _predict_patient(
    model: UNet, test_ds: BraTSBinaryDataset, case_id: str, device: torch.device, threshold: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(imgs_np, raw_lbl_np, pred_bin_np)` for all slices of `case_id`."""
    imgs_t, raw_lbl = test_ds.get_patient_volume(case_id)
    preds = []
    for start in range(0, imgs_t.shape[0], 32):
        logits = model(imgs_t[start : start + 32].to(device))
        p = (torch.sigmoid(logits) >= threshold).squeeze(1).cpu().numpy().astype(np.uint8)
        preds.append(p)
    return imgs_t.numpy(), raw_lbl, np.concatenate(preds, axis=0)


def cmd_explore(args: argparse.Namespace) -> None:
    """Visualize a raw `.nii.gz` patient (interactive slider or saved multi-panel PNG)."""
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    img_path = args.data_root / "imagesTr" / f"{args.case}.nii.gz"
    lbl_path = args.data_root / "labelsTr" / f"{args.case}.nii.gz"
    img = np.asarray(nib.load(str(img_path)).dataobj, dtype=np.float32)
    lbl = np.asarray(nib.load(str(lbl_path)).dataobj, dtype=np.uint8)

    z0 = args.slice if args.slice is not None else int(np.argmax((lbl > 0).sum(axis=(0, 1))))
    modality_names = ["0: FLAIR", "1: T1w", "2: T1gd", "3: T2w"]

    if args.save:
        fig, axes = plt.subplots(1, 6, figsize=(17, 3.6), facecolor="#0f1117")
        for c in range(4):
            sl = np.rot90(img[:, :, z0, c])
            vmin, vmax = _contrast_window(sl)
            axes[c].imshow(sl, cmap="gray", vmin=vmin, vmax=vmax)
            axes[c].set_title(modality_names[c], color="white", fontsize=10, fontweight="bold")
            axes[c].axis("off")

        flair_sl = np.rot90(img[:, :, z0, 0])
        vmin, vmax = _contrast_window(flair_sl)

        # Panel 5: Multi-class mask
        axes[4].imshow(flair_sl, cmap="gray", vmin=vmin, vmax=vmax)
        axes[4].imshow(np.rot90(lbl[:, :, z0]), cmap=MULTICLASS_CMAP, vmin=0, vmax=3, interpolation="nearest")
        axes[4].set_title(f"4-Class Mask (z={z0})", color="white", fontsize=10, fontweight="bold")
        axes[4].axis("off")

        # Panel 6: Binary whole-tumor target (Project 04)
        axes[5].imshow(flair_sl, cmap="gray", vmin=vmin, vmax=vmax)
        axes[5].imshow(np.rot90((lbl[:, :, z0] > 0).astype(np.uint8)), cmap=BINARY_CMAP, vmin=0, vmax=1, interpolation="nearest")
        axes[5].set_title("Binary Target (Slide 06)", color="#7dd3fc", fontsize=10, fontweight="bold")
        axes[5].axis("off")

        legend_handles = [
            Patch(facecolor=(0.20, 0.80, 0.35, 0.8), label="Edema (1)"),
            Patch(facecolor=(0.95, 0.75, 0.10, 0.9), label="Non-enhancing (2)"),
            Patch(facecolor=(0.95, 0.22, 0.22, 0.9), label="Enhancing (3)"),
            Patch(facecolor=(0.15, 0.78, 0.96, 0.8), label="Binary Tumor (1|2|3)"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=4,
            frameon=True,
            facecolor="#1c212b",
            edgecolor="#334155",
            labelcolor="white",
            fontsize=9,
        )
        fig.suptitle(f"{args.case} — MRI Modalities & Binary Whole-Tumor Target", color="white", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0.08, 1, 0.93])
        fig.savefig(args.save, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Saved exploration figure -> {args.save}")
        return

    # Interactive Matplotlib axial slice scrubber
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8))
    plt.subplots_adjust(bottom=0.2)

    handles = []
    for c in range(4):
        sl = np.rot90(img[:, :, z0, c])
        vmin, vmax = _contrast_window(sl)
        h = axes[c].imshow(sl, cmap="gray", vmin=vmin, vmax=vmax)
        axes[c].set_title(modality_names[c])
        axes[c].axis("off")
        handles.append(h)

    flair_sl = np.rot90(img[:, :, z0, 0])
    vmin, vmax = _contrast_window(flair_sl)
    bg_h = axes[4].imshow(flair_sl, cmap="gray", vmin=vmin, vmax=vmax)
    mk_h = axes[4].imshow(np.rot90(lbl[:, :, z0]), cmap=MULTICLASS_CMAP, vmin=0, vmax=3, interpolation="nearest")
    axes[4].set_title(f"FLAIR + Mask (z={z0})")
    axes[4].axis("off")

    slider_ax = plt.axes([0.2, 0.06, 0.6, 0.05])
    z_slider = Slider(slider_ax, "Axial Slice z", 0, img.shape[2] - 1, valinit=z0, valstep=1)

    def _update(_val):
        z = int(z_slider.val)
        for c in range(4):
            handles[c].set_data(np.rot90(img[:, :, z, c]))
        bg_h.set_data(np.rot90(img[:, :, z, 0]))
        mk_h.set_data(np.rot90(lbl[:, :, z]))
        axes[4].set_title(f"FLAIR + Mask (z={z})")
        fig.canvas.draw_idle()

    z_slider.on_changed(_update)
    fig.suptitle(f"Interactive BraTS Explorer: {args.case}")
    plt.show()


def cmd_predict(args: argparse.Namespace) -> None:
    """Plot Best, Median, and Worst test patients with TP/FP/FN error maps."""
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = PROJECT_DIR / args.run

    model, cfg, metrics, test_ds = _load_run(run_dir, args.data_root, DEVICE)

    ranked = sorted(metrics["per_patient"], key=lambda p: p["dice"])
    selected = [
        ("Best", ranked[-1]),
        ("Median", ranked[len(ranked) // 2]),
        ("Worst", ranked[0]),
    ]

    fig, axes = plt.subplots(len(selected), 4, figsize=(12.5, 9.2), facecolor="#0f1117")
    col_titles = [
        f"Input ({cfg['modalities'][0]})",
        "Ground Truth (Binary)",
        "U-Net Prediction",
        "Error Map (TP / FP / FN)",
    ]

    for row, (tag, info) in enumerate(selected):
        cid = info["case_id"]
        imgs, raw_lbl, preds = _predict_patient(model, test_ds, cid, DEVICE, threshold=cfg["threshold"])
        gt_bin = (raw_lbl > 0).astype(np.uint8)

        # Pick slice with largest ground-truth tumor area
        best_z = int(np.argmax(gt_bin.sum(axis=(1, 2))))
        bg, vmin, vmax = _prep_display(np.rot90(imgs[best_z, 0]))
        gt_sl = np.rot90(gt_bin[best_z])
        pr_sl = np.rot90(preds[best_z])
        err_sl = _error_map(pr_sl, gt_sl)

        panels = [
            (bg, None, None, None),
            (bg, gt_sl, BINARY_CMAP, (0, 1)),
            (bg, pr_sl, BINARY_CMAP, (0, 1)),
            (bg, err_sl, ERROR_CMAP, (0, 3)),
        ]
        for col, (base_im, ov, cmap, clim) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(base_im, cmap="gray", vmin=vmin, vmax=vmax)
            if ov is not None:
                ax.imshow(ov, cmap=cmap, vmin=clim[0], vmax=clim[1], interpolation="nearest")
            if row == 0:
                ax.set_title(col_titles[col], color="white", fontsize=10, fontweight="bold", pad=6)
            if col == 0:
                ax.set_ylabel(
                    f"{tag}: {cid}\n3D Dice={info['dice']:.3f}\nRec={info['recall']:.2f}",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
            ax.set_xticks([])
            ax.set_yticks([])

    legend_handles = [
        Patch(facecolor=(0.18, 0.82, 0.38, 0.85), label="True Positive (TP)"),
        Patch(facecolor=(0.95, 0.22, 0.22, 0.85), label="False Positive (FP)"),
        Patch(facecolor=(0.98, 0.80, 0.12, 0.90), label="False Negative (FN)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#1c212b",
        edgecolor="#334155",
        labelcolor="white",
        fontsize=9.5,
    )
    fig.suptitle(
        f"Test Set Qualitative Analysis — {cfg['run_name']} (Mean 3D Dice = {metrics['dice_mean']:.4f})",
        color="white",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])

    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Saved prediction grid -> {args.save}")
    else:
        plt.show()


def cmd_compare(args: argparse.Namespace) -> None:
    """Print a benchmark table across runs and plot side-by-side overlays on one test case."""
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loaded = []
    print("\n=== Experiment Comparison (Held-Out Test Set, Patient-Level 3D) ===")
    header = (
        f"{'Run':<24} | {'Modalities':<12} | {'Loss':<8} | "
        f"{'Dice':<13} | {'IoU':<6} | {'Prec':<6} | {'Rec':<6} | {'Small':<6} | {'EdemaR':<6} | {'EnhR':<6}"
    )
    print(header)
    print("-" * len(header))

    for r in args.runs:
        run_dir = PROJECT_DIR / r
        model, cfg, m, test_ds = _load_run(run_dir, args.data_root, DEVICE)
        loaded.append((model, cfg, m, test_ds))
        sub = m.get("subregion_recall_mean", {})
        small_str = f"{m['small_tumor_dice']:.4f}" if m.get("small_tumor_dice") is not None else "  N/A "
        print(
            f"{cfg['run_name']:<24} | {'+'.join(cfg['modalities']):<12} | {cfg['loss']:<8} | "
            f"{m['dice_mean']:.4f}±{m['dice_std']:.3f} | {m['iou_mean']:.4f} | "
            f"{m['precision_mean']:.4f} | {m['recall_mean']:.4f} | "
            f"{small_str} | {sub.get('edema', 0):.4f} | {sub.get('enhancing', 0):.4f}"
        )

    # Pick common test patient for visual comparison (use --case or median case of first run)
    first_metrics = loaded[0][2]
    if args.case:
        case_id = args.case
    else:
        ranked = sorted(first_metrics["per_patient"], key=lambda p: p["dice"])
        case_id = ranked[len(ranked) // 2]["case_id"]

    # Load FLAIR background + multi-class GT for consistent visual backdrop
    first_cfg = loaded[0][1]
    slice_range = tuple(first_cfg["slice_range"])
    cache_dir = PROJECT_DIR / f".cache_{first_cfg['image_size']}_z{slice_range[0]}_{slice_range[1]}"
    ref_ds = BraTSBinaryDataset(
        root_dir=args.data_root,
        case_ids=[case_id],
        modalities=["flair"],
        slice_range=slice_range,
        image_size=first_cfg["image_size"],
        cache_dir=cache_dir if cache_dir.exists() else None,
        augment=False,
    )
    ref_imgs, ref_raw_lbl = ref_ds.get_patient_volume(case_id)
    gt_bin = (ref_raw_lbl > 0).astype(np.uint8)
    best_z = int(np.argmax(gt_bin.sum(axis=(1, 2))))
    flair_bg, vmin, vmax = _prep_display(np.rot90(ref_imgs[best_z, 0].numpy()))
    gt_sl = np.rot90(gt_bin[best_z])

    n_cols = 1 + len(loaded)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.6 * n_cols, 4.0), facecolor="#0f1117")
    if n_cols == 1:
        axes = [axes]

    axes[0].imshow(flair_bg, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].imshow(np.rot90(ref_raw_lbl[best_z]), cmap=MULTICLASS_CMAP, vmin=0, vmax=3, interpolation="nearest")
    axes[0].set_title(f"Ground Truth ({case_id})\nGreen=Edema | Red=Enh", color="white", fontsize=9.5, fontweight="bold")
    axes[0].axis("off")

    for i, (model, cfg, m, test_ds) in enumerate(loaded, start=1):
        _, _, preds = _predict_patient(model, test_ds, case_id, DEVICE, threshold=cfg["threshold"])
        pr_sl = np.rot90(preds[best_z])
        err_sl = _error_map(pr_sl, gt_sl)
        case_dice = next(p["dice"] for p in m["per_patient"] if p["case_id"] == case_id)

        axes[i].imshow(flair_bg, cmap="gray", vmin=vmin, vmax=vmax)
        axes[i].imshow(err_sl, cmap=ERROR_CMAP, vmin=0, vmax=3, interpolation="nearest")
        axes[i].set_title(
            f"{'+'.join(cfg['modalities'])} | {cfg['loss']}\nCase Dice={case_dice:.3f} (Test={m['dice_mean']:.3f})",
            color="white",
            fontsize=9.5,
            fontweight="bold",
        )
        axes[i].axis("off")

    legend_handles = [
        Patch(facecolor=(0.18, 0.82, 0.38, 0.85), label="TP"),
        Patch(facecolor=(0.95, 0.22, 0.22, 0.85), label="FP"),
        Patch(facecolor=(0.98, 0.80, 0.12, 0.90), label="FN"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#1c212b",
        edgecolor="#334155",
        labelcolor="white",
        fontsize=9,
    )
    fig.suptitle(f"Model Comparison on Held-Out Test Case {case_id}", color="white", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.92])

    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"\nSaved comparison figure -> {args.save}")
    else:
        plt.show()


def _square_brain_crop(sl: np.ndarray, pad: int = 5) -> tuple[slice, slice]:
    """Compute a tight square bounding box around non-zero brain tissue for clean framing."""
    ys, xs = np.nonzero(sl != 0)
    h, w = sl.shape
    if ys.size == 0:
        return slice(0, h), slice(0, w)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    side = max(y1 - y0, x1 - x0) + 2 * pad
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    r0 = max(0, min(h - side, cy - side // 2))
    c0 = max(0, min(w - side, cx - side // 2))
    r1 = min(h, r0 + side)
    c1 = min(w, c0 + side)
    return slice(r0, r1), slice(c0, c1)


def _draw_header(fig, kicker: str, headline: str, subtitle: str, y_top: float = 0.955) -> None:
    """Place a restrained editorial header with a crisp top rule."""
    fig.text(0.045, y_top, kicker, fontsize=8.3, fontweight="bold", color=C_COBALT)
    fig.text(0.045, y_top - 0.036, headline, fontsize=15.5, fontweight="bold", color=INK)
    fig.text(0.045, y_top - 0.067, subtitle, fontsize=9.6, color=INK_MUTED)
    line = matplotlib.lines.Line2D(
        [0.045, 0.955], [y_top - 0.088, y_top - 0.088],
        transform=fig.transFigure, color=RULE, linewidth=0.9,
    )
    fig.add_artist(line)


def _frame_scan_ax(ax, border_color: str = RULE, border_width: float = 0.9) -> None:
    """Style a radiological specimen axis with pure black backdrop and hairline frame."""
    ax.set_facecolor(SCAN_BG)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(border_color)
        spine.set_linewidth(border_width)


def _draw_iso_dice_contours(
    ax,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    levels: list[float],
    avoid_points: list[tuple[float, float]] | None = None,
) -> None:
    """Overlay smooth iso-Dice hyperbolas D = 2PR / (P + R) on a Precision-Recall plot."""
    r = np.linspace(max(xlim[0], 0.05), xlim[1], 300)
    avoid = avoid_points or []
    for d in levels:
        # Solve D = 2PR/(P+R) for P = DR / (2R - D)
        denom = 2.0 * r - d
        valid = denom > 1e-4
        p = np.full_like(r, np.nan)
        p[valid] = (d * r[valid]) / denom[valid]
        in_box = valid & (p >= ylim[0]) & (p <= ylim[1])
        if in_box.sum() < 4:
            continue
        ax.plot(r[in_box], p[in_box], color=RULE, lw=0.85, linestyle="-", zorder=1)
        # Pick a clean label anchor near the right end, staying away from borders and highlighted points
        idxs = np.where(in_box)[0]
        chosen = None
        for idx in reversed(idxs):
            lx, ly = float(r[idx]), float(p[idx])
            if lx < xlim[0] + 0.06 or ly > ylim[1] - 0.025:
                continue
            if any(abs(lx - ax_x) < 0.06 and abs(ly - ax_y) < 0.05 for ax_x, ax_y in avoid):
                continue
            chosen = (lx, ly)
            break
        if chosen is not None:
            ax.text(
                chosen[0] - 0.004, chosen[1] + 0.005, f"Dice {d:.2f}",
                fontsize=7.3, color=INK_FAINT, ha="right", va="bottom", zorder=2,
            )


def _load_all_run_metadata(runs_root: Path) -> dict[str, dict]:
    """Load config, history, and test_metrics for the 5 benchmark runs."""
    run_names = [
        "t1gd_bce_dice",
        "flair_bce_dice",
        "flair_t1gd_bce_dice",
        "flair_t1gd_bce",
        "flair_t1gd_dice",
    ]
    bundle: dict[str, dict] = {}
    for name in run_names:
        rdir = runs_root / name
        bundle[name] = {
            "dir": rdir,
            "cfg": json.loads((rdir / "config.json").read_text(encoding="utf-8")),
            "hist": json.loads((rdir / "history.json").read_text(encoding="utf-8")),
            "test": json.loads((rdir / "test_metrics.json").read_text(encoding="utf-8")),
        }
    return bundle


def _predict_case_for_run(run_dir: Path, case_id: str, data_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one run and return (imgs_np, raw_lbl_np, pred_bin_np) for a single patient."""
    model, cfg, _, test_ds = _load_run(run_dir, data_root, DEVICE)
    return _predict_patient(model, test_ds, case_id, DEVICE, threshold=cfg["threshold"])


def _build_fig1_problem_anatomy(data_root: Path, out_path: Path) -> None:
    """Figure 1: Four MRI modalities, brain-only Z-score separation, and axial slice coverage."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from dataset import normalize_volume_brain_only

    _apply_editorial_rc()

    # Load raw BRATS_263 for crisp full-res 240x240 anatomical specimens
    case_id = "BRATS_263"
    img_raw = np.asarray(nib.load(data_root / "imagesTr" / f"{case_id}.nii.gz").dataobj, dtype=np.float32)
    lbl_raw = np.asarray(nib.load(data_root / "labelsTr" / f"{case_id}.nii.gz").dataobj, dtype=np.uint8)
    z0 = int(np.argmax((lbl_raw > 0).sum(axis=(0, 1))))  # peak tumor axial slice in the native grid
    img_norm = normalize_volume_brain_only(img_raw)

    # Cohort-wide axial coverage and tissue proportions across all 150 patients
    splits = json.loads((PROJECT_DIR / "splits_150_seed42.json").read_text(encoding="utf-8"))
    all_ids = splits["train"] + splits["val"] + splits["test"]
    z_counts = np.zeros(155, dtype=np.int64)
    class_counts = np.zeros(4, dtype=np.int64)
    total_voxels_retained = 0
    for cid in all_ids:
        lbl = np.asarray(nib.load(data_root / "labelsTr" / f"{cid}.nii.gz").dataobj, dtype=np.uint8)
        z_counts += (lbl > 0).sum(axis=(0, 1))
        retained = lbl[:, :, 30:125]
        total_voxels_retained += retained.size
        for c in range(4):
            class_counts[c] += int((retained == c).sum())

    pct_in_window = 100.0 * z_counts[30:125].sum() / z_counts.sum()
    fg_pct = 100.0 * class_counts[1:].sum() / total_voxels_retained
    tumor_total = class_counts[1:].sum()
    ed_pct = 100.0 * class_counts[1] / tumor_total
    ne_pct = 100.0 * class_counts[2] / tumor_total
    en_pct = 100.0 * class_counts[3] / tumor_total

    fig = plt.figure(figsize=(14.6, 8.1), facecolor=PAPER)
    _draw_header(
        fig,
        kicker="01  ·  DATA & PROBLEM FORMULATION  ·  MSD TASK01 BRATS (n = 150 PATIENTS)",
        headline="Two complementary MRI channels isolate a 1.7% foreground tumor target",
        subtitle=(
            f"Raw axial MRI modalities on {case_id} (z = {z0}) paired with 3D brain-only Z-score separation "
            f"and cohort-wide axial slice coverage (z = 30..124)."
        ),
        y_top=0.955,
    )

    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.0], hspace=0.34, left=0.045, right=0.955, top=0.835, bottom=0.075)
    top_gs = outer[0].subgridspec(1, 5, wspace=0.09)
    bot_gs = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.26)

    flair_rot = np.rot90(img_raw[:, :, z0, 0])
    crop_r, crop_c = _square_brain_crop(flair_rot, pad=10)

    specs = [
        (0, "FLAIR", "Suppresses CSF · edema bright", True),
        (1, "T1w", "Baseline structural anatomy", False),
        (2, "T1gd", "Contrast leaks into active rim", True),
        (3, "T2w", "Bright CSF confounds edema", False),
    ]
    for col, name, caption, selected in specs:
        ax = fig.add_subplot(top_gs[0, col])
        sl = np.rot90(img_raw[:, :, z0, col])[crop_r, crop_c]
        disp, vmin, vmax = _prep_display(sl)
        ax.imshow(disp, cmap="gray", vmin=vmin, vmax=vmax)
        _frame_scan_ax(ax, border_color=C_COBALT if selected else RULE, border_width=1.8 if selected else 0.8)
        badge = "  ·  INPUT" if selected else ""
        ax.set_title(
            f"{name}{badge}",
            loc="left",
            fontsize=9.5,
            fontweight="bold" if selected else "medium",
            color=C_COBALT if selected else INK_MUTED,
            pad=6,
        )
        ax.text(
            0.0, -0.075, caption, transform=ax.transAxes,
            fontsize=8.0, color=INK if selected else INK_MUTED, ha="left", va="top",
        )

    # Panel 5: Expert 3-tissue mask + crisp binary whole-tumor contour
    ax_mask = fig.add_subplot(top_gs[0, 4])
    bg_crop, vmin, vmax = _prep_display(flair_rot[crop_r, crop_c])
    lbl_crop = np.rot90(lbl_raw[:, :, z0])[crop_r, crop_c]
    ax_mask.imshow(bg_crop, cmap="gray", vmin=vmin, vmax=vmax)
    ax_mask.imshow(lbl_crop, cmap=MULTICLASS_CMAP, vmin=0, vmax=3, interpolation="nearest")
    ax_mask.contour((lbl_crop > 0).astype(float), levels=[0.5], colors=[C_ICE], linewidths=1.25, linestyles="-")
    _frame_scan_ax(ax_mask, border_color=C_ICE, border_width=1.4)
    ax_mask.set_title("Expert Mask  →  Binary", loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=6)
    ax_mask.text(
        0.0, -0.075, "Cyan outline = combined classes 1+2+3",
        transform=ax_mask.transAxes, fontsize=8.0, color=INK_MUTED, ha="left", va="top",
    )

    # Bottom-Left: Brain-only Z-score intensity separation (healthy brain vs whole tumor)
    ax_dist = fig.add_subplot(bot_gs[0, 0])
    bins = np.linspace(-2.6, 5.2, 85)
    centers = 0.5 * (bins[:-1] + bins[1:])
    brain_mask = img_raw[..., 0] > 0
    tumor_mask = lbl_raw > 0
    healthy_mask = brain_mask & (~tumor_mask)

    h_flair, _ = np.histogram(img_norm[..., 0][healthy_mask], bins=bins, density=True)
    t_flair, _ = np.histogram(img_norm[..., 0][tumor_mask], bins=bins, density=True)
    t_enh, _ = np.histogram(img_norm[..., 2][lbl_raw == 3], bins=bins, density=True)

    # Gentle 3-point smoothing for clean editorial density curves
    kernel = np.array([0.2, 0.6, 0.2])
    h_flair = np.convolve(h_flair, kernel, mode="same")
    t_flair = np.convolve(t_flair, kernel, mode="same")
    t_enh = np.convolve(t_enh, kernel, mode="same")

    ax_dist.fill_between(centers, h_flair, color=C_SLATE, alpha=0.18, lw=0)
    ax_dist.plot(centers, h_flair, color=C_SLATE, lw=1.4, label="Healthy brain (FLAIR)")
    ax_dist.fill_between(centers, t_flair, color=C_TEAL, alpha=0.22, lw=0)
    ax_dist.plot(centers, t_flair, color=C_TEAL, lw=2.1, label="Whole tumor (FLAIR)")
    ax_dist.plot(centers, t_enh, color=C_CORAL, lw=1.8, linestyle="--", label="Enhancing rim (T1gd)")
    ax_dist.axvline(0.0, color=INK_FAINT, lw=0.9, linestyle=":")
    ax_dist.text(0.20, ax_dist.get_ylim()[1] * 0.94, "Z = 0\n(brain mean)", fontsize=7.6, color=INK_FAINT, va="top", ha="left")

    ax_dist.set_title("Brain-Only Z-Score Intensity Separation (BRATS_263)", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=8)
    ax_dist.set_xlabel("Standardized voxel intensity  (x − μ_brain) / σ_brain", fontsize=8.8)
    ax_dist.set_ylabel("Density", fontsize=8.8)
    ax_dist.set_xlim(-2.5, 5.0)
    ax_dist.set_yticks([])
    ax_dist.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Bottom-Right: Axial slice coverage + nested class-imbalance strip
    right_sub = bot_gs[0, 1].subgridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.58)
    ax_z = fig.add_subplot(right_sub[0, 0])
    zs = np.arange(155)
    z_share = 100.0 * z_counts / z_counts.sum()
    ax_z.axvspan(30, 124, color=C_COBALT, alpha=0.09, lw=0)
    ax_z.axvline(30, color=C_COBALT, lw=1.0, linestyle="--", alpha=0.75)
    ax_z.axvline(124, color=C_COBALT, lw=1.0, linestyle="--", alpha=0.75)
    ax_z.fill_between(zs, z_share, color=C_COBALT, alpha=0.24, lw=0)
    ax_z.plot(zs, z_share, color=C_COBALT, lw=2.0)

    peak_z = int(np.argmax(z_counts))
    ax_z.text(
        77, z_share.max() * 1.10,
        f"Retained window z = 30..124 (95 slices)\ncaptures {pct_in_window:.1f}% of all tumor voxels",
        fontsize=8.0,
        fontweight="bold",
        color=C_COBALT,
        ha="center",
        va="bottom",
    )
    ax_z.text(14, z_share.max() * 0.38, "Dropped\n(empty)", fontsize=7.5, color=INK_FAINT, ha="center")
    ax_z.text(140, z_share.max() * 0.38, "Dropped\n(empty)", fontsize=7.5, color=INK_FAINT, ha="center")
    ax_z.set_title("Axial Tumor Distribution Across All 150 Patients", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=8)
    ax_z.set_xlabel("Axial slice index z  (0 = inferior, 154 = superior)", fontsize=8.5)
    ax_z.set_ylabel("% of tumor", fontsize=8.5)
    ax_z.set_xlim(0, 154)
    ax_z.set_ylim(0, z_share.max() * 1.38)
    ax_z.grid(axis="y", alpha=0.6)

    # Bottom-Right strip: Tumor tissue composition bar + foreground ratio callout
    ax_bar = fig.add_subplot(right_sub[1, 0])
    ax_bar.barh([0], [ed_pct], color=C_EMERALD, alpha=0.82, height=0.58)
    ax_bar.barh([0], [ne_pct], left=[ed_pct], color=C_OCHRE, alpha=0.88, height=0.58)
    ax_bar.barh([0], [en_pct], left=[ed_pct + ne_pct], color=C_CORAL, alpha=0.85, height=0.58)
    ax_bar.text(ed_pct / 2, 0, f"Edema  {ed_pct:.1f}%", color="white", fontsize=8.0, fontweight="bold", ha="center", va="center")
    ax_bar.text(ed_pct + ne_pct / 2, 0, f"Non-enh {ne_pct:.1f}%", color="white", fontsize=7.4, fontweight="bold", ha="center", va="center")
    ax_bar.text(ed_pct + ne_pct + en_pct / 2, 0, f"Enh {en_pct:.1f}%", color="white", fontsize=7.6, fontweight="bold", ha="center", va="center")
    ax_bar.set_xlim(0, 100)
    ax_bar.set_ylim(-0.55, 0.72)
    ax_bar.axis("off")
    ax_bar.text(
        0.0, 0.56,
        f"Inside retained slices:  {100.0 - fg_pct:.2f}% background  vs.  {fg_pct:.2f}% whole tumor  (composition below)",
        fontsize=8.3, fontweight="bold", color=INK, va="bottom", ha="left",
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    print(f"Saved {out_path}")


def _build_fig2_rq1_complementarity(meta: dict[str, dict], data_root: Path, out_path: Path) -> None:
    """Figure 2: RQ1 paired modality slopegraph, tissue subregion recall, and opposite rescue scans."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    _apply_editorial_rc()

    r_t1 = meta["t1gd_bce_dice"]["test"]
    r_fl = meta["flair_bce_dice"]["test"]
    r_hy = meta["flair_t1gd_bce_dice"]["test"]

    by_id = {
        "t1": {p["case_id"]: p for p in r_t1["per_patient"]},
        "fl": {p["case_id"]: p for p in r_fl["per_patient"]},
        "hy": {p["case_id"]: p for p in r_hy["per_patient"]},
    }
    cases = sorted(by_id["hy"].keys())

    fig = plt.figure(figsize=(15.2, 8.0), facecolor=PAPER)
    _draw_header(
        fig,
        kicker="02  ·  RQ1 · MODALITY ABLATION  ·  FIXED BCE + SOFT DICE LOSS",
        headline="FLAIR captures peritumoral edema; T1gd rescues low-FLAIR tumor cores",
        subtitle=(
            "Paired 3D Dice trajectories across all 25 held-out test patients, post-hoc tissue recall, "
            "and two complementary rescue cases."
        ),
        y_top=0.955,
    )

    outer = GridSpec(1, 3, figure=fig, width_ratios=[1.35, 0.92, 1.48], wspace=0.28, left=0.045, right=0.96, top=0.825, bottom=0.095)

    # --- Panel A: Paired Slopegraph (T1gd -> FLAIR -> FLAIR+T1gd) ---
    ax_s = fig.add_subplot(outer[0, 0])
    xs = [0, 1, 2]
    flair_rescues = {"BRATS_077", "BRATS_258", "BRATS_152"}
    t1gd_rescues = {"BRATS_243", "BRATS_018"}

    for cid in cases:
        ys = [by_id["t1"][cid]["dice"], by_id["fl"][cid]["dice"], by_id["hy"][cid]["dice"]]
        if cid in flair_rescues:
            ax_s.plot(xs, ys, color=C_TEAL, lw=1.9, alpha=0.92, marker="o", ms=4.2, zorder=4)
        elif cid in t1gd_rescues:
            ax_s.plot(xs, ys, color=C_OCHRE, lw=1.9, alpha=0.95, marker="o", ms=4.2, zorder=4)
        else:
            ax_s.plot(xs, ys, color=C_SLATE, lw=0.85, alpha=0.28, marker="o", ms=2.4, zorder=2)

    means = [r_t1["dice_mean"], r_fl["dice_mean"], r_hy["dice_mean"]]
    col_colors = [C_SLATE, C_TEAL, C_COBALT]
    ax_s.plot(xs, means, color=INK, lw=2.6, linestyle="-", zorder=6)
    for x, m, c in zip(xs, means, col_colors):
        ax_s.scatter([x], [m], s=88, facecolor=c, edgecolor=PAPER, linewidth=1.6, zorder=7)
        ax_s.text(x, 1.015, f"{m:.3f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=c)
        ax_s.axvline(x, color=RULE, lw=0.7, zorder=1)
    ax_s.text(1.0, 1.075, "Cohort mean 3D Dice", ha="center", va="bottom", fontsize=8.0, color=INK_FAINT)

    # Direct clean labels on highlighted rescue cases
    ax_s.text(-0.06, by_id["t1"]["BRATS_077"]["dice"] + 0.015, "BRATS_077\n(0.00 → 0.77)", ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL)
    ax_s.text(-0.06, by_id["t1"]["BRATS_258"]["dice"] + 0.015, "BRATS_258", ha="right", va="center", fontsize=7.6, fontweight="bold", color=C_TEAL)
    ax_s.text(-0.06, by_id["t1"]["BRATS_152"]["dice"] - 0.025, "BRATS_152", ha="right", va="center", fontsize=7.6, color=C_TEAL)
    ax_s.text(1.04, by_id["fl"]["BRATS_243"]["dice"] - 0.032, "BRATS_243\n(FLAIR 0.51 → 0.89)", ha="left", va="top", fontsize=7.6, fontweight="bold", color="#A97010")
    ax_s.annotate(
        "BRATS_018\n(0.59 → 0.83)",
        xy=(1.0, by_id["fl"]["BRATS_018"]["dice"]),
        xytext=(1.42, 0.565),
        ha="left", va="center", fontsize=7.4, color="#A97010",
        arrowprops=dict(arrowstyle="-", color=C_OCHRE, lw=0.75, connectionstyle="arc3,rad=-0.12"),
    )

    ax_s.set_xlim(-0.48, 2.22)
    ax_s.set_ylim(-0.04, 1.11)
    ax_s.set_xticks(xs)
    ax_s.set_xticklabels(["T1gd\nalone", "FLAIR\nalone", "FLAIR + T1gd\n(combined)"], fontsize=8.8, fontweight="bold", color=INK)
    ax_s.set_ylabel("3D Patient Dice", fontsize=9.0)
    ax_s.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_s.spines["bottom"].set_visible(False)
    ax_s.tick_params(axis="x", length=0, pad=6)
    ax_s.set_title("A. Paired Patient Trajectories (n = 25)", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=10)

    # Compact inline legend under Panel A
    ax_s.text(
        0.0, -0.145,
        "Teal: FLAIR rescues T1gd (edema)   ·   Ochre: T1gd rescues FLAIR (core)   ·   Combined beats T1gd on 23/25 cases",
        transform=ax_s.transAxes, fontsize=7.6, color=INK_MUTED,
    )

    # --- Panel B: Tissue Subregion Recall Dumbbell Chart ---
    ax_d = fig.add_subplot(outer[0, 1])
    tissues = [
        ("enhancing", "Enhancing rim\n(20.4% of tumor)"),
        ("non_enhancing", "Non-enhancing\n(17.1% of tumor)"),
        ("edema", "Edema\n(62.5% of tumor)"),
    ]
    y_pos = np.arange(len(tissues))
    for i, (key, _label) in enumerate(tissues):
        v_t1 = 100.0 * r_t1["subregion_recall_mean"][key]
        v_fl = 100.0 * r_fl["subregion_recall_mean"][key]
        v_hy = 100.0 * r_hy["subregion_recall_mean"][key]
        ax_d.plot([min(v_t1, v_fl, v_hy), max(v_t1, v_fl, v_hy)], [i, i], color=RULE, lw=3.0, solid_capstyle="round", zorder=2)
        ax_d.scatter([v_t1], [i], s=78, color=C_SLATE, edgecolor=PAPER, lw=1.2, zorder=4, label="T1gd" if i == 0 else None)
        ax_d.scatter([v_fl], [i], s=78, color=C_TEAL, edgecolor=PAPER, lw=1.2, zorder=5, label="FLAIR" if i == 0 else None)
        ax_d.scatter([v_hy], [i], s=92, color=C_COBALT, edgecolor=PAPER, lw=1.4, zorder=6, label="FLAIR + T1gd" if i == 0 else None)

        # Clean non-overlapping value labels
        if key == "edema":
            ax_d.text(v_t1, i - 0.22, f"{v_t1:.1f}%", ha="center", va="top", fontsize=8.0, color=C_SLATE, fontweight="bold")
            ax_d.text(v_fl - 1.5, i + 0.19, f"{v_fl:.1f}%", ha="right", va="bottom", fontsize=8.0, color=C_TEAL, fontweight="bold")
            ax_d.text(v_hy + 1.2, i - 0.22, f"{v_hy:.1f}%", ha="left", va="top", fontsize=8.4, color=C_COBALT, fontweight="bold")
            ax_d.annotate(
                "+26.8 pp", xy=((v_t1 + v_hy) / 2, i + 0.06), xytext=((v_t1 + v_hy) / 2, i + 0.34),
                ha="center", fontsize=7.8, fontweight="bold", color=C_COBALT,
            )
        else:
            ax_d.text(min(v_t1, v_fl) - 1.5, i - 0.21, f"{min(v_t1, v_fl):.1f}%", ha="center", va="top", fontsize=7.8, color=INK_MUTED)
            ax_d.text(v_hy + 1.8, i, f"{v_hy:.1f}%", ha="left", va="center", fontsize=8.4, color=C_COBALT, fontweight="bold")

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([lbl for _, lbl in tissues], fontsize=8.5, color=INK)
    ax_d.set_xlim(42, 104)
    ax_d.set_ylim(-0.65, 2.65)
    ax_d.set_xlabel("Mean Recall Within Tissue (%)", fontsize=8.8)
    ax_d.grid(axis="x", alpha=0.7)
    ax_d.legend(frameon=False, fontsize=8.0, loc="lower left", ncol=1)
    ax_d.set_title("B. Tissue Subregion Recall", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=10)

    # --- Panel C: Radiological Proof (2 opposite rescue cases x 3 models) ---
    scan_gs = outer[0, 2].subgridspec(2, 3, wspace=0.06, hspace=0.46)
    demo_cases = [
        ("BRATS_258", "FLAIR rescues edema halo"),
        ("BRATS_243", "T1gd rescues tumor core"),
    ]
    run_cols = [
        ("t1gd_bce_dice", "T1gd"),
        ("flair_bce_dice", "FLAIR"),
        ("flair_t1gd_bce_dice", "FLAIR + T1gd"),
    ]

    first_scan_ax = None
    # Fetch FLAIR reference background + predictions for both demo cases
    for row_i, (cid, story) in enumerate(demo_cases):
        fl_imgs, raw_lbl, pred_fl = _predict_case_for_run(meta["flair_bce_dice"]["dir"], cid, data_root)
        _, _, pred_t1 = _predict_case_for_run(meta["t1gd_bce_dice"]["dir"], cid, data_root)
        _, _, pred_hy = _predict_case_for_run(meta["flair_t1gd_bce_dice"]["dir"], cid, data_root)
        preds_map = {"t1gd_bce_dice": pred_t1, "flair_bce_dice": pred_fl, "flair_t1gd_bce_dice": pred_hy}

        gt_bin = (raw_lbl > 0).astype(np.uint8)
        z = int(np.argmax(gt_bin.sum(axis=(1, 2))))
        bg_rot = np.rot90(fl_imgs[z, 0])
        crop_r, crop_c = _square_brain_crop(bg_rot, pad=5)
        bg_disp, vmin, vmax = _prep_display(bg_rot[crop_r, crop_c])
        gt_sl = np.rot90(gt_bin[z])[crop_r, crop_c]

        for col_i, (rname, rlabel) in enumerate(run_cols):
            ax = fig.add_subplot(scan_gs[row_i, col_i])
            if row_i == 0 and col_i == 0:
                first_scan_ax = ax
            pr_sl = np.rot90(preds_map[rname][z])[crop_r, crop_c]
            emap = _error_map(pr_sl, gt_sl)
            d_val = next(p["dice"] for p in meta[rname]["test"]["per_patient"] if p["case_id"] == cid)

            ax.imshow(bg_disp, cmap="gray", vmin=vmin, vmax=vmax)
            ax.imshow(emap, cmap=ERROR_CMAP, vmin=0, vmax=3, interpolation="nearest")
            ax.contour(gt_sl.astype(float), levels=[0.5], colors=["white"], linewidths=0.75, alpha=0.65)
            _frame_scan_ax(ax, border_color=C_COBALT if col_i == 2 else RULE, border_width=1.4 if col_i == 2 else 0.8)

            ax.set_title(
                f"{rlabel}  ·  {d_val:.3f}",
                fontsize=8.2,
                fontweight="bold" if col_i == 2 else "medium",
                color=C_COBALT if col_i == 2 else INK,
                pad=4,
            )
            if col_i == 0:
                ax.text(
                    0.0, 1.15,
                    f"{cid} — {story}",
                    transform=ax.transAxes, fontsize=8.5, fontweight="bold",
                    color=C_TEAL if row_i == 0 else "#A97010", ha="left", va="bottom",
                )

    # Panel C header aligned cleanly with first scan axis
    if first_scan_ax is not None:
        p0_box = first_scan_ax.get_position()
        fig.text(p0_box.x0, 0.842, "C. Opposite Rescue Cases (Error Maps)", fontsize=10.2, fontweight="bold", color=INK)
    legend_handles = [
        Patch(facecolor=C_EMERALD, alpha=0.78, label="True Positive (TP)"),
        Patch(facecolor=C_CORAL, alpha=0.82, label="False Positive (FP)"),
        Patch(facecolor=C_OCHRE, alpha=0.85, label="False Negative (FN)"),
        matplotlib.lines.Line2D([0], [0], color=INK_MUTED, lw=1.0, label="White line = expert contour"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(0.96, 0.015),
        ncol=4,
        frameon=False,
        fontsize=8.0,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    print(f"Saved {out_path}")


def _build_fig3_rq2_loss_imbalance(meta: dict[str, dict], data_root: Path, out_path: Path) -> None:
    """Figure 3: RQ2 per-patient Soft Dice vs BCE gain by tumor volume, PR iso-Dice map, and BRATS_438."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    _apply_editorial_rc()

    t_bce = meta["flair_t1gd_bce"]["test"]
    t_hyb = meta["flair_t1gd_bce_dice"]["test"]
    t_dic = meta["flair_t1gd_dice"]["test"]
    by_bce = {p["case_id"]: p for p in t_bce["per_patient"]}
    by_dic = {p["case_id"]: p for p in t_dic["per_patient"]}
    median_v = t_dic["median_tumor_voxels"]

    rows = []
    for cid, p_d in by_dic.items():
        p_b = by_bce[cid]
        rows.append((p_d["tumor_voxels"], cid, p_d["dice"] - p_b["dice"], p_b["dice"], p_d["dice"]))
    rows.sort()

    fig = plt.figure(figsize=(15.0, 8.0), facecolor=PAPER)
    _draw_header(
        fig,
        kicker="03  ·  RQ2 · LOSS FUNCTION ABLATION  ·  FIXED FLAIR + T1gd INPUT",
        headline="Soft Dice beats pure BCE on 20 of 25 patients—with the sharpest gains on small tumors",
        subtitle=(
            "Paired Dice shift (Soft Dice − BCE) vs. tumor volume, precision–recall iso-Dice geometry across all 5 runs, "
            "and recovery on the smallest test tumor."
        ),
        y_top=0.955,
    )

    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.15], wspace=0.26, left=0.055, right=0.955, top=0.83, bottom=0.095)

    # --- Panel A (Left): Lollipop ΔDice vs Tumor Volume (log x-axis) ---
    ax_l = fig.add_subplot(outer[0, 0])
    vols = np.array([r[0] for r in rows], dtype=float)
    deltas = np.array([r[2] for r in rows], dtype=float)

    ax_l.axvspan(vols.min() * 0.82, median_v, color=SURFACE, alpha=0.85, zorder=0)
    ax_l.axhline(0.0, color=INK, lw=0.9, zorder=2)
    ax_l.axvline(median_v, color=INK_FAINT, lw=1.0, linestyle="--", zorder=2)

    for v, cid, d, _, _ in rows:
        col = C_EMERALD if d >= 0 else C_CORAL
        ax_l.plot([v, v], [0.0, d], color=col, lw=1.8, alpha=0.82, zorder=3)
        ax_l.scatter([v], [d], s=48, color=col, edgecolor=PAPER, lw=0.9, zorder=4)

    # Annotate landmark small-tumor recoveries
    callouts = {
        "BRATS_438": (12, 8, "BRATS_438 (+0.135)\nSmallest tumor"),
        "BRATS_077": (10, 6, "BRATS_077 (+0.102)"),
        "BRATS_444": (10, 4, "BRATS_444 (+0.099)"),
        "BRATS_428": (8, 5, "BRATS_428 (+0.059)"),
    }
    for v, cid, d, _, _ in rows:
        if cid in callouts:
            dx, dy, txt = callouts[cid]
            ax_l.annotate(
                txt,
                xy=(v, d),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold" if cid == "BRATS_438" else "medium",
                color=C_EMERALD,
                va="bottom" if dy > 0 else "top",
                arrowprops=dict(arrowstyle="-", color=C_EMERALD, lw=0.7, alpha=0.7),
            )

    ax_l.set_xscale("log")
    ax_l.set_xlim(4500, 65000)
    ax_l.set_ylim(-0.042, 0.165)
    ax_l.set_xticks([5000, 10000, 20000, 40000, 60000])
    ax_l.set_xticklabels(["5k", "10k", "20k", "40k", "60k"], fontsize=8.5)
    ax_l.set_xlabel("Ground-truth tumor size (resized voxels, log scale)", fontsize=8.8)
    ax_l.set_ylabel("Δ 3D Dice  (Soft Dice − BCE)", fontsize=9.0)
    ax_l.grid(axis="y", alpha=0.65)
    ax_l.set_title("A. Per-Patient Dice Gain from Soft Dice over BCE", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=10)

    # Small vs Large half headers + summary callout
    ax_l.text(9800, 0.156, "SMALL HALF (n = 13)\nBCE 0.768 → Dice 0.797 (+2.9 pp)", ha="center", va="top",
              fontsize=7.8, fontweight="bold", color=INK_MUTED)
    ax_l.text(36500, 0.156, "LARGE HALF (n = 12)\nBCE 0.871 → Dice 0.885 (+1.4 pp)", ha="center", va="top",
              fontsize=7.8, fontweight="bold", color=INK_MUTED)
    ax_l.text(median_v * 1.04, -0.036, "Median\n(19,109)", fontsize=7.4, color=INK_FAINT, ha="left", va="bottom")

    # --- Panel B (Top-Right): Precision-Recall Iso-Dice Geometry (All 5 Runs) ---
    right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[1.22, 0.96], hspace=0.48)
    ax_pr = fig.add_subplot(right_gs[0, 0])
    xlim, ylim = (0.58, 0.95), (0.72, 0.935)
    _draw_iso_dice_contours(ax_pr, xlim, ylim, [0.65, 0.70, 0.75, 0.80, 0.85, 0.90])

    model_specs = [
        ("t1gd_bce_dice", "T1gd · BCE+Dice", C_SLATE, (10, 6), "left", False),
        ("flair_bce_dice", "FLAIR · BCE+Dice", C_TEAL, (-12, 8), "right", True),
        ("flair_t1gd_bce", "FLAIR+T1gd · BCE", C_SLATE, (-12, -22), "right", True),
        ("flair_t1gd_bce_dice", "FLAIR+T1gd · BCE+Dice", C_COBALT, (12, -16), "left", True),
        ("flair_t1gd_dice", "FLAIR+T1gd · Soft Dice", C_EMERALD, (10, 16), "left", True),
    ]
    pts = {}
    for rname, label, col, (dx, dy), ha, use_line in model_specs:
        t = meta[rname]["test"]
        rec, prec, dice = t["recall_mean"], t["precision_mean"], t["dice_mean"]
        pts[rname] = (rec, prec)
        ax_pr.scatter([rec], [prec], s=95, color=col, edgecolor=PAPER, lw=1.6, zorder=5)
        ax_pr.annotate(
            f"{label}\n(Dice {dice:.3f})",
            xy=(rec, prec),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if rname in ("flair_t1gd_dice", "flair_t1gd_bce_dice") else "medium",
            color=col if col != C_SLATE else INK_MUTED,
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.65) if use_line else None,
        )

    # Subtle directional arrow from BCE -> Soft Dice showing simultaneous Precision + Recall gain
    p0, p1 = pts["flair_t1gd_bce"], pts["flair_t1gd_dice"]
    ax_pr.annotate(
        "", xy=p1, xytext=p0,
        arrowprops=dict(arrowstyle="->", color=C_EMERALD, lw=1.4, shrinkA=7, shrinkB=7),
        zorder=4,
    )
    ax_pr.set_xlim(*xlim)
    ax_pr.set_ylim(*ylim)
    ax_pr.set_xlabel("Mean 3D Recall", fontsize=8.8)
    ax_pr.set_ylabel("Mean 3D Precision", fontsize=8.8)
    ax_pr.set_title("B. Precision–Recall Iso-Dice Space (All 5 Runs)", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=8)

    # --- Panel C (Bottom-Right): Smallest test tumor BRATS_438 across 3 losses ---
    case_gs = right_gs[1, 0].subgridspec(1, 3, wspace=0.08)
    cid = "BRATS_438"
    fl_imgs, raw_lbl, pred_bce = _predict_case_for_run(meta["flair_t1gd_bce"]["dir"], cid, data_root)
    _, _, pred_hyb = _predict_case_for_run(meta["flair_t1gd_bce_dice"]["dir"], cid, data_root)
    _, _, pred_dic = _predict_case_for_run(meta["flair_t1gd_dice"]["dir"], cid, data_root)

    gt_bin = (raw_lbl > 0).astype(np.uint8)
    z = int(np.argmax(gt_bin.sum(axis=(1, 2))))
    bg_rot = np.rot90(fl_imgs[z, 0])
    crop_r, crop_c = _square_brain_crop(bg_rot, pad=5)
    bg_disp, vmin, vmax = _prep_display(bg_rot[crop_r, crop_c])
    gt_sl = np.rot90(gt_bin[z])[crop_r, crop_c]

    loss_panels = [
        ("flair_t1gd_bce", "BCE", pred_bce, C_SLATE),
        ("flair_t1gd_bce_dice", "BCE + Soft Dice", pred_hyb, C_COBALT),
        ("flair_t1gd_dice", "Soft Dice", pred_dic, C_EMERALD),
    ]
    first_c_ax = None
    for col_i, (rname, rlabel, pred_vol, col) in enumerate(loss_panels):
        ax = fig.add_subplot(case_gs[0, col_i])
        if col_i == 0:
            first_c_ax = ax
        pr_sl = np.rot90(pred_vol[z])[crop_r, crop_c]
        emap = _error_map(pr_sl, gt_sl)
        pinfo = next(p for p in meta[rname]["test"]["per_patient"] if p["case_id"] == cid)
        ax.imshow(bg_disp, cmap="gray", vmin=vmin, vmax=vmax)
        ax.imshow(emap, cmap=ERROR_CMAP, vmin=0, vmax=3, interpolation="nearest")
        ax.contour(gt_sl.astype(float), levels=[0.5], colors=["white"], linewidths=0.75, alpha=0.65)
        _frame_scan_ax(ax, border_color=col if col_i == 2 else RULE, border_width=1.6 if col_i == 2 else 0.8)
        ax.set_title(
            f"{rlabel}\nDice {pinfo['dice']:.3f}  ·  Rec {100*pinfo['recall']:.0f}%",
            fontsize=8.2,
            fontweight="bold" if col_i == 2 else "medium",
            color=col if col_i > 0 else INK_MUTED,
            pad=5,
        )

    if first_c_ax is not None:
        cbox = first_c_ax.get_position()
        fig.text(
            cbox.x0, cbox.y1 + 0.062,
            "C. Smallest Test Tumor Recovery — BRATS_438 (5,419 voxels; FP < 3%)",
            fontsize=9.6, fontweight="bold", color=INK,
        )
    legend_handles = [
        Patch(facecolor=C_EMERALD, alpha=0.78, label="TP"),
        Patch(facecolor=C_CORAL, alpha=0.82, label="FP"),
        Patch(facecolor=C_OCHRE, alpha=0.85, label="FN (missed rim)"),
    ]
    fig.legend(handles=legend_handles, loc="lower right", bbox_to_anchor=(0.955, 0.015), ncol=3, frameon=False, fontsize=8.0)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    print(f"Saved {out_path}")


def _build_fig4_learning_dynamics(meta: dict[str, dict], out_path: Path) -> None:
    """Figure 4: Validation 3D Dice trajectories, checkpoint selection, cosine LR, and BCE vs Dice loss scales."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    _apply_editorial_rc()

    fig = plt.figure(figsize=(14.8, 7.4), facecolor=PAPER)
    _draw_header(
        fig,
        kicker="04  ·  OPTIMIZATION & CHECKPOINTING  ·  15 EPOCHS · ADAMW + COSINE ANNEALING",
        headline="FLAIR models peak by epochs 2–6; validation checkpointing locks in generalization",
        subtitle=(
            "Validation 3D Dice across all 5 runs (circles mark saved best_model.pt checkpoints), "
            "cosine learning-rate decay, and raw BCE vs. Soft Dice loss scales."
        ),
        y_top=0.955,
    )

    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.48, 1.0], wspace=0.28, left=0.055, right=0.955, top=0.825, bottom=0.10)

    # --- Panel A (Left): Validation 3D Dice trajectories with direct right-margin labels ---
    ax_v = fig.add_subplot(outer[0, 0])
    curve_specs = [
        ("flair_t1gd_dice", "FLAIR+T1gd · Soft Dice", C_EMERALD, 2.3, "-", 0.855),
        ("flair_t1gd_bce_dice", "FLAIR+T1gd · BCE+Dice", C_COBALT, 2.3, "-", 0.818),
        ("flair_t1gd_bce", "FLAIR+T1gd · BCE", C_SLATE, 1.7, "--", 0.781),
        ("flair_bce_dice", "FLAIR · BCE+Dice", C_TEAL, 1.9, "-", 0.744),
        ("t1gd_bce_dice", "T1gd · BCE+Dice", C_CORAL, 1.8, ":", 0.547),
    ]

    ax_v.axvspan(2, 6, color=SURFACE, alpha=0.9, zorder=0)
    ax_v.text(4.0, 0.425, "All FLAIR runs peak\nin epochs 2–6", ha="center", va="bottom", fontsize=7.8, color=INK_MUTED)

    for rname, label, col, lw, ls, label_y in curve_specs:
        hist = meta[rname]["hist"]
        test = meta[rname]["test"]
        ep = [h["epoch"] for h in hist]
        vd = [h["val_dice"] for h in hist]
        best_i = int(np.argmax(vd))
        best_ep, best_vd = ep[best_i], vd[best_i]

        ax_v.plot(ep, vd, color=col, lw=lw, linestyle=ls, zorder=3)
        ax_v.scatter([best_ep], [best_vd], s=82, facecolor=PAPER, edgecolor=col, lw=2.1, zorder=5)
        # Direct right-margin label with subtle connector
        ax_v.plot([15.15, 15.55], [vd[-1], label_y], color=col, lw=0.7, alpha=0.65, clip_on=False)
        ax_v.text(
            15.65, label_y,
            f"{label}\nVal {best_vd:.3f} (ep {best_ep}) → Test {test['dice_mean']:.3f}",
            fontsize=7.7,
            fontweight="bold" if rname in ("flair_t1gd_dice", "flair_t1gd_bce_dice") else "medium",
            color=col if col != C_SLATE else INK_MUTED,
            va="center",
            ha="left",
            clip_on=False,
        )

    ax_v.set_xlim(0.8, 22.8)
    ax_v.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax_v.set_ylim(0.40, 0.895)
    ax_v.set_xlabel("Epoch", fontsize=9.0)
    ax_v.set_ylabel("Validation 3D Patient Dice", fontsize=9.0)
    ax_v.grid(axis="y", alpha=0.7)
    # Trim bottom spine to epoch 15.3 so direct labels float cleanly in open margin
    ax_v.spines["bottom"].set_bounds(1, 15)
    ax_v.set_title("A. Validation 3D Dice & Selected Checkpoints (○)", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=10)

    # --- Panel B (Right): Stacked Cosine LR + Raw Loss Scale Contrast ---
    right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[0.82, 1.25], hspace=0.68)

    # Top-Right: Cosine Annealing LR
    ax_lr = fig.add_subplot(right_gs[0, 0])
    hist_ref = meta["flair_t1gd_bce_dice"]["hist"]
    eps = [h["epoch"] for h in hist_ref]
    lrs = [h["lr"] * 1e3 for h in hist_ref]  # x 10^-3
    ax_lr.axvspan(2, 6, color=SURFACE, alpha=0.9, zorder=0)
    ax_lr.fill_between(eps, lrs, color=C_COBALT, alpha=0.14, lw=0)
    ax_lr.plot(eps, lrs, color=C_COBALT, lw=2.0)
    ax_lr.set_xlim(1, 15)
    ax_lr.set_xticks([1, 5, 10, 15])
    ax_lr.set_ylim(0, 1.12)
    ax_lr.set_xlabel("Epoch", fontsize=8.3)
    ax_lr.set_ylabel(r"LR ($\times 10^{-3}$)", fontsize=8.5)
    ax_lr.grid(axis="y", alpha=0.6)
    ax_lr.set_title("B. Cosine Annealing Learning Rate", loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=8)

    # Bottom-Right: Dual-scale comparison showing why raw BCE loss looks deceptively tiny
    loss_gs = right_gs[1, 0].subgridspec(1, 2, wspace=0.34)
    ax_bce = fig.add_subplot(loss_gs[0, 0])
    h_bce = meta["flair_t1gd_bce"]["hist"]
    ax_bce.plot(eps, [h["train_loss"] for h in h_bce], color=C_SLATE, lw=2.0, label="Train")
    ax_bce.plot(eps, [h["val_loss"] for h in h_bce], color=C_CORAL, lw=1.6, linestyle="--", label="Val")
    ax_bce.set_title("Pure BCE (98.3% bg)", loc="left", fontsize=8.5, fontweight="bold", color=INK_MUTED, pad=5)
    ax_bce.set_xlabel("Epoch", fontsize=8.3)
    ax_bce.set_ylabel("Raw loss", fontsize=8.3)
    ax_bce.set_xticks([1, 5, 10, 15])
    ax_bce.set_ylim(0, 0.042)
    ax_bce.grid(axis="y", alpha=0.6)
    ax_bce.legend(frameon=False, fontsize=7.6, loc="upper right")

    ax_dic = fig.add_subplot(loss_gs[0, 1])
    h_dic = meta["flair_t1gd_dice"]["hist"]
    ax_dic.plot(eps, [h["train_loss"] for h in h_dic], color=C_EMERALD, lw=2.0, label="Train")
    ax_dic.plot(eps, [h["val_loss"] for h in h_dic], color=C_CORAL, lw=1.6, linestyle="--", label="Val")
    ax_dic.set_title("Soft Dice (overlap)", loc="left", fontsize=8.5, fontweight="bold", color=C_EMERALD, pad=5)
    ax_dic.set_xlabel("Epoch", fontsize=8.3)
    ax_dic.set_xticks([1, 5, 10, 15])
    ax_dic.set_ylim(0, 0.42)
    ax_dic.grid(axis="y", alpha=0.6)
    ax_dic.legend(frameon=False, fontsize=7.6, loc="upper right")

    bce_box = ax_bce.get_position()
    fig.text(
        bce_box.x0, bce_box.y1 + 0.045,
        "C. Raw Loss Scale Gap (~10×): BCE vs. Soft Dice",
        fontsize=9.6, fontweight="bold", color=INK,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    print(f"Saved {out_path}")


def _build_fig5_error_archaeology(meta: dict[str, dict], data_root: Path, out_path: Path) -> None:
    """Figure 5: 25-patient Precision-Recall cohort map + 3 opposing diagnostic archetypes."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    _apply_editorial_rc()

    best_meta = meta["flair_t1gd_dice"]
    test = best_meta["test"]
    patients = test["per_patient"]
    median_v = test["median_tumor_voxels"]

    fig = plt.figure(figsize=(15.2, 8.2), facecolor=PAPER)
    _draw_header(
        fig,
        kicker="05  ·  ERROR ARCHAEOLOGY  ·  TOP MODEL: FLAIR + T1gd · SOFT DICE (MEAN TEST DICE = 0.839)",
        headline="Decomposing Dice into precision and recall reveals two opposite failure modes",
        subtitle=(
            "All 25 held-out test patients mapped in precision–recall space (circle area scaled by tumor volume), "
            "paired with three contrasting clinical archetypes."
        ),
        y_top=0.955,
    )

    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.38], wspace=0.28, left=0.055, right=0.96, top=0.815, bottom=0.085)

    # --- Panel A (Left): 25-Patient Precision-Recall Cohort Map ---
    ax_m = fig.add_subplot(outer[0, 0])
    xlim, ylim = (0.50, 1.03), (0.36, 1.03)
    by_id = {p["case_id"]: p for p in patients}
    _draw_iso_dice_contours(
        ax_m, xlim, ylim, [0.60, 0.70, 0.80, 0.90, 0.95],
        avoid_points=[(by_id["BRATS_321"]["recall"], by_id["BRATS_321"]["precision"])],
    )
    ax_m.plot([0.50, 1.0], [0.50, 1.0], color=RULE, lw=0.9, linestyle="--", zorder=1)
    ax_m.text(0.52, 0.535, "Precision = Recall", fontsize=7.4, color=INK_FAINT, rotation=42)

    highlight_ids = {"BRATS_263", "BRATS_438", "BRATS_321"}
    for p in patients:
        size = 38 + 210 * (p["tumor_voxels"] / 56000.0)
        is_small = p["tumor_voxels"] <= median_v
        col = C_TEAL if is_small else C_COBALT
        ax_m.scatter(
            [p["recall"]], [p["precision"]],
            s=size, color=col, alpha=0.78, edgecolor=PAPER, lw=1.2, zorder=4,
        )
        if p["case_id"] in highlight_ids:
            ring_col = C_EMERALD if p["case_id"] == "BRATS_263" else (C_OCHRE if p["case_id"] == "BRATS_438" else C_CORAL)
            ax_m.scatter(
                [p["recall"]], [p["precision"]],
                s=size + 110, facecolor="none", edgecolor=ring_col, lw=2.0, zorder=5,
            )

    # Crisp, collision-free annotations for the 3 archetypes + BRATS_077
    p263 = by_id["BRATS_263"]
    ax_m.annotate(
        f"BRATS_263 · Best (Dice {p263['dice']:.3f})\nBalanced boundary (P 94% · R 94%)",
        xy=(p263["recall"], p263["precision"]), xytext=(0.60, 0.975),
        fontsize=7.9, fontweight="bold", color=C_EMERALD, va="center",
        arrowprops=dict(arrowstyle="->", color=C_EMERALD, lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )
    p438 = by_id["BRATS_438"]
    ax_m.annotate(
        f"BRATS_438 · Under-segmenter\nDice {p438['dice']:.3f} (P 97% · R 58%)\nMisses subtle edema rim",
        xy=(p438["recall"], p438["precision"]), xytext=(0.515, 0.80),
        fontsize=7.8, fontweight="bold", color="#A97010", va="top",
        arrowprops=dict(arrowstyle="->", color=C_OCHRE, lw=1.0, connectionstyle="arc3,rad=-0.10"),
    )
    p321 = by_id["BRATS_321"]
    ax_m.annotate(
        f"BRATS_321 · Over-segmenter\nDice {p321['dice']:.3f} (P 43% · R 99.6%)\nFinds 100% of tumor + extra FPs",
        xy=(p321["recall"], p321["precision"]), xytext=(0.56, 0.43),
        fontsize=7.8, fontweight="bold", color=C_CORAL, va="center",
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.0, connectionstyle="arc3,rad=0.10"),
    )
    p077 = by_id["BRATS_077"]
    ax_m.annotate(
        f"BRATS_077 (Dice {p077['dice']:.3f})",
        xy=(p077["recall"], p077["precision"]), xytext=(0.62, 0.65),
        fontsize=7.4, color=INK_MUTED,
        arrowprops=dict(arrowstyle="-", color=INK_FAINT, lw=0.7),
    )

    ax_m.set_xlim(*xlim)
    ax_m.set_ylim(*ylim)
    ax_m.set_xlabel("3D Patient Recall  (TP / [TP + FN])", fontsize=9.0)
    ax_m.set_ylabel("3D Patient Precision  (TP / [TP + FP])", fontsize=9.0)
    ax_m.set_title("A. Cohort Precision–Recall Landscape (n = 25)", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=10)

    # Compact size & color legend inside bottom-left of Panel A
    legend_pts = [
        matplotlib.lines.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEAL, ms=7, label="Small tumor (≤ median)"),
        matplotlib.lines.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_COBALT, ms=9.5, label="Large tumor (> median)"),
    ]
    ax_m.legend(handles=legend_pts, frameon=False, fontsize=7.9, loc="lower left")

    # --- Panel B (Right): 3-Row Archetype Strip (FLAIR | 3-Tissue GT | Error Map | 3D Voxel Composition) ---
    grid_gs = outer[0, 1].subgridspec(3, 4, width_ratios=[1.0, 1.0, 1.0, 1.15], wspace=0.09, hspace=0.22)
    archetypes = [
        ("BRATS_263", "Best · Balanced", C_EMERALD),
        ("BRATS_438", "Under-segmenter", "#A97010"),
        ("BRATS_321", "Over-segmenter", C_CORAL),
    ]
    col_headers = ["FLAIR Input", "Expert 3-Tissue", "Error Map", "3D Voxel Share (TP / FN / FP)"]

    model, cfg, _, test_ds = _load_run(best_meta["dir"], data_root, DEVICE)
    first_b_ax = None
    for row_i, (cid, role, accent) in enumerate(archetypes):
        imgs, raw_lbl, preds = _predict_patient(model, test_ds, cid, DEVICE, threshold=cfg["threshold"])
        gt_bin = (raw_lbl > 0).astype(np.uint8)
        z = int(np.argmax(gt_bin.sum(axis=(1, 2))))

        bg_rot = np.rot90(imgs[z, 0])
        crop_r, crop_c = _square_brain_crop(bg_rot, pad=5)
        bg_disp, vmin, vmax = _prep_display(bg_rot[crop_r, crop_c])
        lbl_sl = np.rot90(raw_lbl[z])[crop_r, crop_c]
        gt_sl = np.rot90(gt_bin[z])[crop_r, crop_c]
        pr_sl = np.rot90(preds[z])[crop_r, crop_c]
        emap = _error_map(pr_sl, gt_sl)

        # 3D patient voxel totals
        tp = int(((preds == 1) & (gt_bin == 1)).sum())
        fp = int(((preds == 1) & (gt_bin == 0)).sum())
        fn = int(((preds == 0) & (gt_bin == 1)).sum())
        union = max(tp + fp + fn, 1)
        tp_p, fn_p, fp_p = 100.0 * tp / union, 100.0 * fn / union, 100.0 * fp / union
        pinfo = by_id[cid]

        # Col 0: FLAIR input
        ax0 = fig.add_subplot(grid_gs[row_i, 0])
        if row_i == 0:
            first_b_ax = ax0
        ax0.imshow(bg_disp, cmap="gray", vmin=vmin, vmax=vmax)
        _frame_scan_ax(ax0, border_color=RULE, border_width=0.8)
        ax0.set_ylabel(f"{cid}\n{role}\nDice {pinfo['dice']:.3f}", fontsize=8.2, fontweight="bold", color=accent, rotation=0, labelpad=46, va="center", ha="right")

        # Col 1: 3-Tissue GT
        ax1 = fig.add_subplot(grid_gs[row_i, 1])
        ax1.imshow(bg_disp, cmap="gray", vmin=vmin, vmax=vmax)
        ax1.imshow(lbl_sl, cmap=MULTICLASS_CMAP, vmin=0, vmax=3, interpolation="nearest")
        _frame_scan_ax(ax1, border_color=RULE, border_width=0.8)

        # Col 2: Error Map
        ax2 = fig.add_subplot(grid_gs[row_i, 2])
        ax2.imshow(bg_disp, cmap="gray", vmin=vmin, vmax=vmax)
        ax2.imshow(emap, cmap=ERROR_CMAP, vmin=0, vmax=3, interpolation="nearest")
        ax2.contour(gt_sl.astype(float), levels=[0.5], colors=["white"], linewidths=0.75, alpha=0.70)
        _frame_scan_ax(ax2, border_color=accent, border_width=1.4)

        # Col 3: Minimal horizontal stacked bar of 3D union (TP / FN / FP)
        ax3 = fig.add_subplot(grid_gs[row_i, 3])
        ax3.barh([0], [tp_p], color=C_EMERALD, alpha=0.85, height=0.34)
        ax3.barh([0], [fn_p], left=[tp_p], color=C_OCHRE, alpha=0.88, height=0.34)
        ax3.barh([0], [fp_p], left=[tp_p + fn_p], color=C_CORAL, alpha=0.86, height=0.34)
        ax3.set_xlim(0, 100)
        ax3.set_ylim(-0.65, 0.72)
        ax3.axis("off")
        ax3.text(0, 0.30, f"TP {tp_p:.0f}%   ·   FN {fn_p:.0f}%   ·   FP {fp_p:.0f}%", fontsize=7.9, fontweight="bold", color=INK)
        ax3.text(
            0, -0.34,
            f"Prec {100*pinfo['precision']:.1f}%   ·   Rec {100*pinfo['recall']:.1f}%\nTumor {pinfo['tumor_voxels']:,} vox",
            fontsize=7.6, color=INK_MUTED, va="top",
        )

        if row_i == 0:
            for c_ax, title in zip((ax0, ax1, ax2, ax3), col_headers):
                c_ax.set_title(title, fontsize=8.4, fontweight="bold", color=INK_MUTED, pad=6)

    if first_b_ax is not None:
        bbox = first_b_ax.get_position()
        fig.text(bbox.x0, 0.838, "B. Diagnostic Case Studies (Peak Tumor Slice + 3D Volume Share)", fontsize=10.2, fontweight="bold", color=INK)

    legend_handles = [
        Patch(facecolor=C_EMERALD, alpha=0.82, label="TP / Edema"),
        Patch(facecolor=C_OCHRE, alpha=0.88, label="FN / Non-enhancing"),
        Patch(facecolor=C_CORAL, alpha=0.86, label="FP / Enhancing"),
    ]
    fig.legend(handles=legend_handles, loc="lower right", bbox_to_anchor=(0.96, 0.015), ncol=3, frameon=False, fontsize=8.0)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    print(f"Saved {out_path}")


def cmd_gallery(args: argparse.Namespace) -> None:
    """Generate the complete 5-figure minimalistic scientific gallery into --out-dir."""
    matplotlib.use("Agg")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_root = PROJECT_DIR / "_runs"
    meta = _load_all_run_metadata(runs_root)

    _build_fig1_problem_anatomy(args.data_root, out_dir / "01_mri_problem_anatomy.png")
    _build_fig2_rq1_complementarity(meta, args.data_root, out_dir / "02_rq1_modality_complementarity.png")
    _build_fig3_rq2_loss_imbalance(meta, args.data_root, out_dir / "03_rq2_loss_imbalance_dynamics.png")
    _build_fig4_learning_dynamics(meta, out_dir / "04_learning_dynamics_and_checkpointing.png")
    _build_fig5_error_archaeology(meta, args.data_root, out_dir / "05_error_archaeology_cohort_map.png")
    print(f"\nGenerated all 5 editorial figures in {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize BraTS MRI scans and U-Net predictions.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gal = sub.add_parser("gallery", help="Generate the full 5-figure minimalistic scientific gallery")
    p_gal.add_argument("--data-root", type=data_path, default=data_path())
    p_gal.add_argument("--out-dir", default=str(PROJECT_DIR / "_exports" / "gallery"),
                       help="Output folder for optional plots (default: _exports/gallery)")

    p_exp = sub.add_parser("explore", help="Explore a raw NIfTI MRI scan")
    p_exp.add_argument("--data-root", type=data_path, default=data_path())
    p_exp.add_argument("--case", default="BRATS_001", help="Patient ID (e.g. BRATS_001)")
    p_exp.add_argument("--slice", type=int, default=None, help="Axial slice index (default: peak tumor)")
    p_exp.add_argument("--save", default=None, help="Save static PNG instead of opening interactive slider")

    p_pred = sub.add_parser("predict", help="Plot Best/Median/Worst test predictions for one run")
    p_pred.add_argument("--data-root", type=data_path, default=data_path())
    p_pred.add_argument("--run", required=True, help="Path to run directory (e.g. _runs/flair_t1gd_bce_dice)")
    p_pred.add_argument("--save", default=None, help="Save figure to PNG path")

    p_cmp = sub.add_parser("compare", help="Compare multiple completed runs side-by-side")
    p_cmp.add_argument("--data-root", type=data_path, default=data_path())
    p_cmp.add_argument("--runs", nargs="+", required=True, help="List of run directories to compare")
    p_cmp.add_argument("--case", default=None, help="Optional specific test patient ID")
    p_cmp.add_argument("--save", default=None, help="Save comparison figure to PNG path")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "gallery":
        cmd_gallery(args)
    elif args.cmd == "explore":
        cmd_explore(args)
    elif args.cmd == "predict":
        cmd_predict(args)
    elif args.cmd == "compare":
        cmd_compare(args)


if __name__ == "__main__":
    main()
