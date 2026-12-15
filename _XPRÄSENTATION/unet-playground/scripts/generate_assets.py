"""Rebuild the slide PNGs and interactive lab data from the saved BraTS experiments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
import nibabel as nib
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
DECK_DIR = SCRIPT_DIR.parent
REPO_DIR = DECK_DIR.parent.parent
sys.path.insert(0, str(REPO_DIR))

from evaluation import score_patient, summarize_patients
from unet import UNet
from visualize import _load_state_dict_compat

# CPU matches the published activation maps even on systems with GPU acceleration.
DEVICE = torch.device("cpu")
FIG_DIR = REPO_DIR / "_figures"
LABS_DIR = DECK_DIR / "labs"
RUNS_DIR = REPO_DIR / "_runs"
RUN_NAMES = (
    "flair_t1gd_bce_dice", "flair_t1gd_dice", "flair_t1gd_bce",
    "flair_bce_dice", "t1gd_bce_dice",
)
DATA_ROOT = REPO_DIR / "_datasets"
CACHE_DIR = REPO_DIR / ".cache_128_z30_125"

# Pure Jet Black + White + International Klein Blue (IKB) palette
BG_GROUND = "#000000"
BG_PLATE = "#000000"
RULE = "#262626"
RULE_HI = "#444444"
INK = "#ffffff"
TEXT = "#d4d4d4"
MUTED = "#8c8c8c"

# Primary pigment: Yves Klein Blue (+ restrained clinical/graph accents only where multi-class needed)
OCHRE = "#4d7cff"      # Luminous Yves Klein Blue (primary accent on jet black)
SAGE = "#26b88e"       # Clinical TP / Edema / positive contrast series
STEEL = "#8c9bb0"      # Neutral cool-gray comparison series
SIENNA = "#e05247"     # Clinical FP / Enhancing / alert series
CHALK = "#ffffff"      # Pure white neutral trace

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Avenir Next", "DejaVu Sans", "Helvetica Neue", "Arial"],
        "axes.edgecolor": RULE_HI,
        "axes.linewidth": 0.8,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "grid.color": "#1e1e1e",
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "figure.facecolor": BG_GROUND,
        "axes.facecolor": BG_PLATE,
    }
)

MULTICLASS_CMAP = ListedColormap(
    [
        (0.0, 0.0, 0.0, 0.0),
        (0.15, 0.72, 0.56, 0.52),  # 1: Edema (teal)
        (0.23, 0.46, 1.00, 0.74),  # 2: Non-enhancing (Yves Klein Blue)
        (0.88, 0.32, 0.28, 0.80),  # 3: Enhancing (clinical red)
    ]
)

ERROR_CMAP = ListedColormap(
    [
        (0.0, 0.0, 0.0, 0.0),
        (0.15, 0.72, 0.56, 0.66),  # TP teal
        (0.88, 0.32, 0.28, 0.82),  # FP red
        (0.30, 0.49, 1.00, 0.86),  # FN Yves Klein Blue
    ]
)

# Monochrome Yves Klein Blue activation colormap (Jet Black -> IKB -> Pure White)
ACT_CMAP = LinearSegmentedColormap.from_list(
    "ikb_mono",
    ["#000000", "#00144d", "#002fa7", "#3b6eff", "#9ebbff", "#ffffff"],
)

LOGIT_CMAP = LinearSegmentedColormap.from_list(
    "ikb_logit",
    ["#d1493f", "#591d19", "#000000", "#002fa7", "#4d7cff", "#e8f0ff"],
)

PROB_CMAP = LinearSegmentedColormap.from_list(
    "ikb_prob",
    ["#000000", "#00175c", "#002fa7", "#4d7cff", "#b3cbff", "#ffffff"],
)


def contrast_window(sl: np.ndarray) -> tuple[float, float]:
    nz = sl[sl != 0]
    if nz.size == 0:
        return 0.0, 1.0
    vmin, vmax = np.percentile(nz, [1, 99.5])
    if vmax <= vmin:
        return float(nz.min()), float(nz.max()) + 1e-5
    return float(vmin), float(vmax)


def prep_gray(sl: np.ndarray) -> tuple[np.ndarray, float, float]:
    vmin, vmax = contrast_window(sl)
    disp = np.where(sl == 0, vmin, sl)
    return disp, vmin, vmax


def save_square_mri(path: Path, sl: np.ndarray, overlay=None, cmap=None, vmax_ov=None, contour=None, contour_color=OCHRE, contour2=None, contour2_color=SAGE):
    fig = plt.figure(figsize=(3.2, 3.2), dpi=180, facecolor=BG_PLATE)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_PLATE)
    disp, vmin, vmax = prep_gray(sl)
    ax.imshow(disp, cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear")
    if overlay is not None:
        ax.imshow(overlay, cmap=cmap, vmin=0, vmax=vmax_ov, interpolation="nearest")
    if contour is not None and contour.any():
        ax.contour(contour.astype(float), levels=[0.5], colors=[contour_color], linewidths=1.5)
    if contour2 is not None and contour2.any():
        ax.contour(contour2.astype(float), levels=[0.5], colors=[contour2_color], linewidths=1.4, linestyles="--")
    ax.axis("off")
    fig.savefig(path, dpi=180, facecolor=BG_PLATE)
    plt.close(fig)


def save_feature_map(path: Path, fmap: np.ndarray, cmap=ACT_CMAP, vmin=None, vmax=None, contour=None):
    fig = plt.figure(figsize=(2.8, 2.8), dpi=160, facecolor=BG_PLATE)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_PLATE)
    if vmin is None or vmax is None:
        lo, hi = np.percentile(fmap, [2, 99.5])
        if hi <= lo:
            lo, hi = float(fmap.min()), float(fmap.max()) + 1e-5
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
    ax.imshow(fmap, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    if contour is not None and contour.any():
        ax.contour(contour.astype(float), levels=[0.5], colors=[OCHRE], linewidths=0.95, alpha=0.85)
    ax.axis("off")
    fig.savefig(path, dpi=160, facecolor=BG_PLATE)
    plt.close(fig)


def run_record(run_name: str, filename: str):
    return json.loads((RUNS_DIR / run_name / filename).read_text(encoding="utf-8"))


def cached_patient(case_id, channels):
    """Read the historical inputs without creating or refreshing the training cache."""
    stack = np.load(CACHE_DIR / f"{case_id}_img.npy", mmap_mode="r")
    labels = np.load(CACHE_DIR / f"{case_id}_lbl.npy", mmap_mode="r")
    return torch.from_numpy(stack[:, channels].astype(np.float32)), labels


def load_model(run_name: str) -> UNet:
    """Use the same legacy checkpoint reader as visualize.py."""
    cfg = run_record(run_name, "config.json")
    model = UNet(in_channels=len(cfg["modalities"]), features=cfg["features"], dropout=cfg["dropout"])
    _load_state_dict_compat(model, RUNS_DIR / run_name / "best_model.pt", DEVICE)
    return model.eval()


def build_chapter1_assets(fig_dir: Path):
    case_dir = fig_dir / "BRATS_263"
    print("1/4  Cover and preprocessing examples")
    raw_img = np.asarray(nib.load(str(DATA_ROOT / "imagesTr" / "BRATS_263.nii.gz")).dataobj, dtype=np.float32)
    raw_lbl = np.asarray(nib.load(str(DATA_ROOT / "labelsTr" / "BRATS_263.nii.gz")).dataobj, dtype=np.uint8)

    z = 54
    flair_54 = np.rot90(raw_img[:, :, z, 0])
    t1w_54 = np.rot90(raw_img[:, :, z, 1])
    t1gd_54 = np.rot90(raw_img[:, :, z, 2])
    t2w_54 = np.rot90(raw_img[:, :, z, 3])
    lbl_54 = np.rot90(raw_lbl[:, :, z])

    # Cover hero plate: jet black + clinical subregions + Yves Klein Blue whole-tumor boundary
    fig = plt.figure(figsize=(5.4, 5.4), dpi=220, facecolor=BG_PLATE)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_PLATE)
    disp, vmin, vmax = prep_gray(flair_54)
    ax.imshow(disp, cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax.imshow(lbl_54, cmap=ListedColormap([
        (0, 0, 0, 0),
        (0.15, 0.72, 0.56, 0.28),
        (0.23, 0.46, 1.00, 0.44),
        (0.88, 0.32, 0.28, 0.52),
    ]), vmin=0, vmax=3, interpolation="nearest")
    ax.contour((lbl_54 > 0).astype(float), levels=[0.5], colors=[OCHRE], linewidths=2.0)
    ax.contour((lbl_54 == 3).astype(float), levels=[0.5], colors=[SIENNA], linewidths=1.2)
    ax.axis("off")
    fig.savefig(fig_dir / "cover-hero.png", dpi=220, facecolor=BG_PLATE)
    plt.close(fig)

    save_square_mri(case_dir / "flair.png", flair_54)
    save_square_mri(case_dir / "t1w.png", t1w_54)
    save_square_mri(case_dir / "t1gd.png", t1gd_54)
    save_square_mri(case_dir / "t2w.png", t2w_54)
    save_square_mri(case_dir / "expert.png", flair_54, overlay=lbl_54, cmap=MULTICLASS_CMAP, vmax_ov=3)
    whole_cmap = ListedColormap([(0.0, 0.0, 0.0, 0.0), (0.20, 0.45, 1.00, 0.70)])
    save_square_mri(
        case_dir / "whole-tumor.png",
        flair_54,
        overlay=(lbl_54 > 0).astype(np.uint8),
        cmap=whole_cmap,
        vmax_ov=1,
        contour=(lbl_54 > 0),
        contour_color="#ffffff",
    )

    for zz in (30, 54, 70, 124):
        sl = np.rot90(raw_img[:, :, zz, 0])
        lb = np.rot90(raw_lbl[:, :, zz])
        save_square_mri(case_dir / f"flair-z{zz}.png", sl, contour=(lb > 0) if lb.any() else None, contour_color=OCHRE)

    # Sagittal slice-range diagram on real BRATS_263
    tumor_x = int(np.argmax((raw_lbl > 0).sum(axis=(1, 2))))
    sag = np.rot90(raw_img[tumor_x, :, :, 0])
    sag_lbl = np.rot90(raw_lbl[tumor_x, :, :])
    H_s, W_s = sag.shape
    fig, ax = plt.subplots(figsize=(3.5, 3.2), dpi=200, facecolor=BG_PLATE)
    ax.set_facecolor(BG_PLATE)
    disp, vmin, vmax = prep_gray(sag)
    ax.imshow(disp, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
    ax.imshow(sag_lbl, cmap=MULTICLASS_CMAP, vmin=0, vmax=3, aspect="auto", interpolation="nearest")
    y_top, y_bot = 154 - 124, 154 - 30
    ax.axhspan(0, y_top, color=BG_PLATE, alpha=0.72)
    ax.axhspan(y_bot, H_s - 1, color=BG_PLATE, alpha=0.72)
    ax.axhline(y_top, color=SAGE, lw=1.2, ls="--")
    ax.axhline(y_bot, color=SAGE, lw=1.2, ls="--")
    ax.axhline(154 - 54, color=CHALK, lw=0.9, alpha=0.85)
    ax.axhline(154 - 70, color=OCHRE, lw=1.1, alpha=0.95)
    ax.text(8, y_top - 4, "z = 124", color=SAGE, fontsize=8.5, fontweight="bold")
    ax.text(8, y_bot + 11, "z = 30", color=SAGE, fontsize=8.5, fontweight="bold")
    ax.text(W_s - 8, 154 - 54 - 3, "z = 54", color=CHALK, fontsize=8, ha="right")
    ax.text(W_s - 8, 154 - 70 - 3, "z = 70", color=OCHRE, fontsize=8, ha="right", fontweight="bold")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(case_dir / "sagittal-range.png", dpi=200, facecolor=BG_PLATE)
    plt.close(fig)

    # Adjacent slices leakage proof
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3), dpi=190, facecolor=BG_GROUND)
    for ax, zz, tag, col in zip(
        axes, [53, 54, 55],
        ["z = 53  (Train?)", "z = 54  (Test?)", "z = 55  (Train?)"],
        [SAGE, SIENNA, SAGE],
    ):
        sl = np.rot90(raw_img[:, :, zz, 0])
        disp, vmin, vmax = prep_gray(sl)
        ax.imshow(disp, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(tag, fontsize=9.2, color=col, fontweight="medium", pad=5)
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.2)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.6)
    fig.savefig(case_dir / "adjacent-slices.png", dpi=190, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # Brain-only Z-score normalization histogram
    flair_3d = raw_img[..., 0]
    brain_vals = flair_3d[flair_3d > 0]
    mean_v, std_v = float(brain_vals.mean()), float(brain_vals.std())
    z_vals = (brain_vals - mean_v) / (std_v + 1e-8)
    raw_vox = float(flair_3d[69, 71, 54])
    z_vox = (raw_vox - mean_v) / (std_v + 1e-8)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.5), dpi=200, facecolor=BG_GROUND)
    for ax in (ax1, ax2):
        ax.set_facecolor(BG_PLATE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.55)
    p99 = np.percentile(brain_vals, 99.7)
    ax1.hist(brain_vals[brain_vals <= p99], bins=55, color=STEEL, alpha=0.78, edgecolor="none")
    ax1.axvline(mean_v, color=CHALK, ls="--", lw=1.0, label=f"mean = {mean_v:.1f}")
    ax1.axvline(raw_vox, color=OCHRE, lw=1.8, label=f"Voxel = {raw_vox:.0f}")
    ax1.set_title("Raw FLAIR (brain > 0)", fontsize=10, color=INK)
    ax1.set_xlabel("Scanner intensity (a.u.)", fontsize=8.5)
    ax1.set_ylabel("Voxels", fontsize=8.5)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")

    ax2.hist(z_vals[(z_vals >= -3.0) & (z_vals <= 4.5)], bins=55, color=SAGE, alpha=0.78, edgecolor="none")
    ax2.axvline(0.0, color=CHALK, ls="--", lw=1.0, label="mean = 0.00")
    ax2.axvline(z_vox, color=OCHRE, lw=1.8, label=f"z = +{z_vox:.2f} SD")
    ax2.set_title("Brain-only Z-score (per scan)", fontsize=10, color=INK)
    ax2.set_xlabel("Standardized intensity (SD)", fontsize=8.5)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(pad=0.8)
    fig.savefig(case_dir / "norm-histogram.png", dpi=200, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # Fixed teaching example. The illustrative jitter exceeds the random training range.
    c_img = np.load(CACHE_DIR / "BRATS_263_img.npy")[24, 0].astype(np.float32)
    c_lbl = (np.load(CACHE_DIR / "BRATS_263_lbl.npy")[24] > 0).astype(np.uint8)
    sl0, mk0 = np.rot90(c_img), np.rot90(c_lbl)
    jittered = np.where(sl0 != 0, sl0 * 1.12 + 0.14, sl0)
    panels = [
        ("Original (128x128)", sl0, mk0, CHALK),
        ("Horizontal flip", np.fliplr(sl0), np.fliplr(mk0), SAGE),
        ("Vertical flip", np.flipud(sl0), np.flipud(mk0), SAGE),
        ("Intensity jitter (brain != 0)", jittered, mk0, OCHRE),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(8.8, 2.4), dpi=200, facecolor=BG_GROUND)
    _, vmin0, vmax0 = prep_gray(sl0)
    for ax, (title, im, mk, col) in zip(axes, panels):
        ax.set_facecolor(BG_PLATE)
        ax.imshow(np.where(im == 0, vmin0, im), cmap="gray", vmin=vmin0, vmax=vmax0, interpolation="nearest")
        ax.contour(mk.astype(float), levels=[0.5], colors=[col], linewidths=1.4)
        ax.set_title(title, fontsize=9, color=INK, pad=6)
        ax.axis("off")
    fig.tight_layout(pad=0.45)
    fig.savefig(case_dir / "augment-grid.png", dpi=200, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def pick_best_channel(act_chw: np.ndarray, tumor_hw: np.ndarray) -> int:
    t_h, t_w = act_chw.shape[1], act_chw.shape[2]
    mask = torch.nn.functional.interpolate(
        torch.from_numpy(tumor_hw.astype(np.float32))[None, None], size=(t_h, t_w), mode="area"
    )[0, 0].numpy() > 0.25
    if not mask.any() or mask.all():
        return int(np.argmax(act_chw.std(axis=(1, 2))))
    best_idx, best_score = 0, -1e9
    for c in range(act_chw.shape[0]):
        ch = act_chw[c]
        s = (float(ch[mask].mean()) - float(ch[~mask].mean())) / (float(ch.std()) + 1e-6)
        if s > best_score:
            best_score, best_idx = s, c
    return best_idx


def build_chapter2_and_3_assets(fig_dir: Path):
    print("2/4  U-Net activations and output maps")
    case_dir = fig_dir / "BRATS_263"
    stages_dir = fig_dir / "unet_stages"
    model = load_model("flair_t1gd_bce_dice")
    c_img = np.load(CACHE_DIR / "BRATS_263_img.npy")[24, [0, 2]].astype(np.float32)
    c_lbl = np.load(CACHE_DIR / "BRATS_263_lbl.npy")[24]
    tumor = (c_lbl > 0)
    x_in = torch.from_numpy(c_img)[None].to(DEVICE)

    # Observe UNet.forward directly. Copy each output before an in-place ReLU can change it.
    layers = {
        "conv": model.downs[0].block[0], "bn": model.downs[0].block[1],
        **{f"enc{i + 1}": layer for i, layer in enumerate(model.downs)},
        "bottleneck": model.bottleneck,
        **{f"dec{4 - i}": layer for i, layer in enumerate(model.decoders)},
    }
    activations = {}

    def capture(name):
        def hook(module, inputs, output):
            activations[name] = output[0].detach().cpu().numpy().copy()
        return hook

    handles = [layer.register_forward_hook(capture(name)) for name, layer in layers.items()]
    try:
        with torch.no_grad():
            logits = model(x_in)
            probs = torch.sigmoid(logits)
    finally:
        for handle in handles:
            handle.remove()

    flair_rot, tumor_rot = np.rot90(c_img[0]), np.rot90(tumor)
    save_square_mri(stages_dir / "input_flair.png", flair_rot, contour=tumor_rot, contour_color=OCHRE)

    # BatchNorm before vs after
    c1_np, bn1_np = activations.pop("conv"), activations.pop("bn")
    brain_mask = (c_img[0] != 0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.55), dpi=200, facecolor=BG_GROUND)
    chs = list(range(8))
    for ax, arr, col, title in [
        (ax1, c1_np, SIENNA, "Before BatchNorm (raw Conv2d)"),
        (ax2, bn1_np, SAGE, "After BatchNorm2d (gamma * x_hat + beta)"),
    ]:
        means = [float(arr[c][brain_mask].mean()) for c in chs]
        stds = [float(arr[c][brain_mask].std()) for c in chs]
        ax.set_facecolor(BG_PLATE)
        ax.axhline(0, color=RULE_HI, lw=0.9, ls="--")
        ax.errorbar(chs, means, yerr=stds, fmt="s", color=col, ecolor=col, elinewidth=1.6, capsize=3.5, markersize=4.8)
        ax.set_title(title, fontsize=9.8, color=INK)
        ax.set_xlabel("Channel index (0–7 of 16)", fontsize=8.5)
        ax.set_ylabel("Mean +/- 1 SD (brain)", fontsize=8.5)
        ax.set_xticks(chs); ax.set_ylim(-3.3, 3.3)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.5)
    fig.tight_layout(pad=0.8)
    fig.savefig(case_dir / "batchnorm-shift.png", dpi=200, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # ReLU before vs after (red/slate < 0 vs Yves Klein Blue > 0)
    pre_relu = np.rot90(bn1_np[0])
    post_relu = np.maximum(0.0, pre_relu)
    zero_pct = 100.0 * float((pre_relu[np.rot90(brain_mask)] <= 0).mean())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.0), dpi=200, facecolor=BG_GROUND)
    lim = 2.6
    arch_div = LinearSegmentedColormap.from_list(
        "arch_div", ["#e05247", "#8f2c26", "#3d1210", "#000000", "#002fa7", "#4d7cff", "#ffffff"]
    )
    im1 = ax1.imshow(pre_relu, cmap=arch_div, vmin=-lim, vmax=lim, interpolation="nearest")
    ax1.set_title("Pre-ReLU (Ch #0: red < 0, Klein Blue > 0)", fontsize=9, color=INK, pad=6)
    ax1.axis("off")
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.ax.tick_params(labelsize=7.5, colors=MUTED)
    im2 = ax2.imshow(post_relu, cmap=ACT_CMAP, vmin=0, vmax=lim, interpolation="nearest")
    ax2.set_title(f"Post-ReLU ({zero_pct:.0f}% of brain clipped to 0)", fontsize=9, color=OCHRE, pad=6)
    ax2.axis("off")
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.ax.tick_params(labelsize=7.5, colors=MUTED)
    fig.tight_layout(pad=0.55)
    fig.savefig(case_dir / "relu-before-after.png", dpi=200, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # The label selects one channel to display. It never enters the model.
    for name, arr in activations.items():
        ch = pick_best_channel(arr, tumor)
        save_feature_map(stages_dir / f"{name}.png", np.rot90(arr[ch]), cmap=ACT_CMAP)

    logits_rot = np.rot90(logits[0, 0].cpu().numpy())
    probs_rot = np.rot90(probs[0, 0].cpu().numpy())
    save_feature_map(stages_dir / "logits.png", logits_rot, cmap=LOGIT_CMAP, vmin=-10, vmax=10)
    save_feature_map(stages_dir / "probs.png", probs_rot, cmap=PROB_CMAP, vmin=0, vmax=1, contour=tumor_rot)

    # Logit -> Sigmoid -> Mask 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.75), dpi=200, facecolor=BG_GROUND)
    im0 = axes[0].imshow(logits_rot, cmap=LOGIT_CMAP, vmin=-10, vmax=10, interpolation="nearest")
    axes[0].set_title(r"1. Raw Logit  $z \in (-\infty, +\infty)$", fontsize=9.4, color=OCHRE, pad=5)
    axes[0].axis("off")
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04); cb0.ax.tick_params(labelsize=7.5, colors=MUTED)

    im1 = axes[1].imshow(probs_rot, cmap=PROB_CMAP, vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title(r"2. Sigmoid Prob  $p = \sigma(z) \in (0, 1)$", fontsize=9.4, color=SAGE, pad=5)
    axes[1].axis("off")
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04); cb1.ax.tick_params(labelsize=7.5, colors=MUTED)

    disp, vmin, vmax = prep_gray(flair_rot)
    axes[2].imshow(disp, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    axes[2].imshow((probs_rot >= 0.5).astype(np.uint8), cmap=ListedColormap([(0,0,0,0), (0.15,0.45,1.0,0.46)]), vmin=0, vmax=1)
    axes[2].contour(tumor_rot.astype(float), levels=[0.5], colors=["#ffffff"], linewidths=1.35)
    axes[2].set_title("3. Mask (p >= 0.5) vs Expert", fontsize=9.4, color=INK, pad=5)
    axes[2].axis("off")
    fig.tight_layout(pad=0.55)
    fig.savefig(case_dir / "logit-to-mask.png", dpi=200, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    return flair_rot, tumor_rot


def read_metrics(run_name, test_ids):
    """Check the plotted means against the 25 saved individual scores."""
    metrics = run_record(run_name, "test_metrics.json")
    records = metrics["per_patient"]
    if sorted(p["case_id"] for p in records) != sorted(test_ids):
        raise ValueError(f"{run_name} does not match the saved test split")
    for key, value in summarize_patients(records).items():
        if key not in ("worst_3", "best_3", "per_patient") and metrics[key] != value:
            raise ValueError(f"{run_name}: {key} differs from the per-patient scores")
    return metrics


def tissue_percentages(split):
    """Use all retained tumor voxels across 150 cases for the tissue proportions."""
    counts = np.zeros(4, dtype=np.int64)
    for group in ("train", "val", "test"):
        for case_id in split[group]:
            labels = np.load(CACHE_DIR / f"{case_id}_lbl.npy", mmap_mode="r")
            counts += np.bincount(labels.ravel(), minlength=4)
    return 100 * counts[1:] / counts[1:].sum()


def build_chapter4_and_5_plots(fig_dir: Path):
    print("3/4  Learning curves, paired results and error maps")
    split = json.loads((REPO_DIR / "splits_150_seed42.json").read_text())
    hybrid = "flair_t1gd_bce_dice"

    # Recorded learning rates and losses alongside the analytical cosine schedule.
    hist = run_record(hybrid, "history.json")
    best = max(hist, key=lambda row: row["val_dice"])
    epoch = best["epoch"]
    ep = [h["epoch"] for h in hist]
    lr = [h["lr"] * 1000.0 for h in hist]
    tr_l = [h["train_loss"] for h in hist]
    va_l = [h["val_loss"] for h in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.05), dpi=210, facecolor=BG_GROUND)
    for ax in (ax1, ax2):
        ax.set_facecolor(BG_PLATE)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.5)
    cfg = run_record(hybrid, "config.json")
    epochs = cfg["epochs"]
    t_dense = np.linspace(0, epochs, 200)
    lr_dense = 0.5 * (cfg["lr"] * 1000) * (1 + np.cos(np.pi * t_dense / epochs))
    ax1.plot(t_dense + 1, lr_dense, color=SAGE, lw=1.8, alpha=0.65)
    ax1.scatter(ep, lr, color=OCHRE, s=28, zorder=4)
    ax1.fill_between(t_dense + 1, 0, lr_dense, color=SAGE, alpha=0.07)
    ax1.set_title(f"Cosine Annealing Schedule (T_max = {epochs})", fontsize=10, color=INK)
    ax1.set_xlabel("Epoch", fontsize=8.8); ax1.set_ylabel("Learning rate (x 10^-3)", fontsize=8.8)
    ax1.set_xlim(0.6, 15.5); ax1.set_ylim(-0.04, 1.08); ax1.set_xticks([1, 4, 8, 12, 15])

    ax2.plot(ep, tr_l, color=SAGE, lw=1.9, marker="o", ms=3.5, label="Train loss")
    ax2.plot(ep, va_l, color=SIENNA, lw=1.9, marker="s", ms=3.5, ls="--", label="Val loss")
    ax2.axvline(epoch, color=OCHRE, lw=1.1, ls=":")
    ax2.annotate(f"Peak Val Dice\n(Ep {epoch} · {best['val_dice']:.3f})",
                 xy=(epoch, best["val_loss"]), xytext=(6.4, 0.42),
                 color=OCHRE, fontsize=8.2,
                 arrowprops=dict(arrowstyle="->", color=OCHRE, lw=1.0))
    ax2.set_title("Train vs. Val Loss (FLAIR+T1gd · Hybrid)", fontsize=10, color=INK)
    ax2.set_xlabel("Epoch", fontsize=8.8); ax2.set_ylabel("Combined loss", fontsize=8.8)
    ax2.set_xticks([1, 4, 8, 12, 15])
    ax2.legend(frameon=False, fontsize=8.4, loc="upper right")
    fig.tight_layout(pad=0.9)
    fig.savefig(fig_dir / "cosine-dynamics.png", dpi=210, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # 2. All 5 runs validation 3D Dice trajectories
    run_specs = [
        ("flair_t1gd_bce_dice", "FLAIR + T1gd · BCE + Dice", OCHRE, "-", 2.3),
        ("flair_t1gd_dice", "FLAIR + T1gd · Soft Dice", SAGE, "-", 2.1),
        ("flair_t1gd_bce", "FLAIR + T1gd · BCE", STEEL, "--", 1.8),
        ("flair_bce_dice", "FLAIR only · BCE + Dice", CHALK, "-", 1.7),
        ("t1gd_bce_dice", "T1gd only · BCE + Dice", SIENNA, ":", 1.9),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.45), dpi=210, facecolor=BG_GROUND)
    ax.set_facecolor(BG_PLATE)
    histories = {name: run_record(name, "history.json") for name in RUN_NAMES}
    peaks = [max(rows, key=lambda row: row["val_dice"])["epoch"]
             for name, rows in histories.items() if name.startswith("flair")]
    ax.axvspan(min(peaks) - 0.3, max(peaks) + 0.3, color=OCHRE, alpha=0.05)
    metrics = {name: read_metrics(name, split["test"]) for name in RUN_NAMES}
    for rname, label, col, ls, lw in run_specs:
        h = histories[rname]
        e, d = [x["epoch"] for x in h], [x["val_dice"] for x in h]
        bi = int(np.argmax(d))
        if d[bi] != metrics[rname]["best_val_dice"]:
            raise ValueError(f"{rname}: best validation Dice differs from history")
        ax.plot(e, d, color=col, ls=ls, lw=lw, label=f"{label}  (ep {e[bi]}: {d[bi]:.3f})", alpha=0.92)
        ax.scatter([e[bi]], [d[bi]], color=BG_PLATE, s=56, marker="o", zorder=6, edgecolors=col, linewidths=2.0)
    ax.set_title("Patient-level 3D Validation Dice Across All 5 Runs (circles = best_model.pt)", fontsize=9.8, color=INK, pad=8)
    ax.set_xlabel("Epoch", fontsize=8.8); ax.set_ylabel("Mean Val 3D Dice (n = 25)", fontsize=8.8)
    ax.set_xticks(range(1, 16)); ax.set_ylim(0.36, 0.87)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.5)
    ax.legend(frameon=True, facecolor=BG_GROUND, edgecolor=RULE_HI, fontsize=8.1, loc="center right", bbox_to_anchor=(0.99, 0.56))
    fig.tight_layout(pad=0.7)
    fig.savefig(fig_dir / "val-curves-all.png", dpi=210, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # 3. RQ1 Subregion Recall grouped bar chart
    rq1_runs = [
        ("t1gd_bce_dice", "T1gd only", SIENNA),
        ("flair_bce_dice", "FLAIR only", STEEL),
        ("flair_t1gd_bce_dice", "FLAIR + T1gd", OCHRE),
    ]
    metrics_rq1 = [metrics[r] for r, _, _ in rq1_runs]
    edema, core, enhancing = tissue_percentages(split)
    cats = ["Whole-Tumor\n3D Dice", f"Edema\n({edema:.1f}% tumor)",
            f"Non-Enhancing\n({core:.1f}%)", f"Enhancing\n({enhancing:.1f}%)"]
    x = np.arange(len(cats)); w = 0.25
    fig, ax = plt.subplots(figsize=(6.8, 3.15), dpi=210, facecolor=BG_GROUND)
    ax.set_facecolor(BG_PLATE)
    for i, ((_, lbl, col), m) in enumerate(zip(rq1_runs, metrics_rq1)):
        vals = [m["dice_mean"], m["subregion_recall_mean"]["edema"], m["subregion_recall_mean"]["non_enhancing"], m["subregion_recall_mean"]["enhancing"]]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, alpha=0.88, label=lbl, edgecolor=BG_PLATE, lw=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.4, color=TEXT)
    ax.set_ylim(0, 1.09); ax.set_ylabel("Mean score (n = 25 test)", fontsize=8.5)
    ax.set_title("RQ1: Whole-Tumor Dice & Tissue Subregion Recall", fontsize=9.8, color=INK, pad=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.5)
    ax.legend(frameon=False, fontsize=8.3, ncol=3, loc="upper left")
    fig.tight_layout(pad=0.6)
    fig.savefig(fig_dir / "rq1-subregions.png", dpi=210, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # Paired patient differences. Case ID is the join key across runs.
    m_bce = metrics["flair_t1gd_bce"]
    m_hyb = metrics[hybrid]
    m_dic = metrics["flair_t1gd_dice"]
    p_bce = {p["case_id"]: p["dice"] for p in m_bce["per_patient"]}
    p_hyb = {p["case_id"]: p["dice"] for p in m_hyb["per_patient"]}
    p_dic = {p["case_id"]: p["dice"] for p in m_dic["per_patient"]}
    p_vox = {p["case_id"]: p["tumor_voxels"] for p in m_dic["per_patient"]}
    med_v = m_dic["median_tumor_voxels"]

    cids = sorted(p_dic.keys())
    diff_hyb = np.array([(p_dic[c] - p_hyb[c]) * 100.0 for c in cids])
    diff_bce = np.array([(p_dic[c] - p_bce[c]) * 100.0 for c in cids])
    is_small = np.array([p_vox[c] <= med_v for c in cids])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 3.35), dpi=210, facecolor=BG_GROUND, sharex=True)
    rng = np.random.default_rng(7)
    y_jit = rng.uniform(-0.24, 0.24, size=len(cids))
    for ax, diffs, label in [(ax1, diff_hyb, "Hybrid"), (ax2, diff_bce, "BCE")]:
        mean_d = diffs.mean()
        wins = np.count_nonzero(diffs > 0)
        title = f"Soft Dice − {label}  ({wins}/{len(diffs)} positive · mean {mean_d:+.2f} pts"
        if label == "BCE":
            peak = int(np.argmax(diffs))
            title += f" · {cids[peak]} {diffs[peak]:+.1f}"
        title += ")"
        ax.set_facecolor(BG_PLATE)
        ax.axvline(0.0, color=MUTED, ls="--", lw=1.05, zorder=1)
        ax.axvline(mean_d, color=OCHRE, ls="-", lw=1.6, zorder=2)
        for small_flag, marker in [(True, "o"), (False, "D")]:
            idx = (is_small == small_flag)
            cols = [SAGE if v >= 0 else SIENNA for v in diffs[idx]]
            ax.scatter(diffs[idx], y_jit[idx], c=cols, marker=marker, s=34, alpha=0.92, edgecolors=BG_PLATE, lw=0.5, zorder=3)
        ax.text(-0.22, 0.44, "No diff (0)", color=MUTED, fontsize=7.0, ha="right", va="center")
        ax.text(mean_d + 0.22, 0.44, f"Mean {mean_d:+.2f}", color=OCHRE, fontsize=7.2, fontweight="semibold", ha="left", va="center")
        ax.set_yticks([]); ax.set_ylim(-0.42, 0.56)
        ax.set_title(title, fontsize=8.8, color=INK, loc="left", pad=4)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.grid(axis="x", alpha=0.4)
    ax2.set_xlabel("Paired patient 3D Dice difference (percentage points)", fontsize=8.5)
    legend_handles = [
        Line2D([], [], marker="o", linestyle="None", markerfacecolor=TEXT, markeredgecolor=BG_PLATE, markeredgewidth=0.5, markersize=5.6, label="Small tumor (≤ median)"),
        Line2D([], [], marker="D", linestyle="None", markerfacecolor=TEXT, markeredgecolor=BG_PLATE, markeredgewidth=0.5, markersize=5.0, label="Large tumor (> median)"),
        Line2D([], [], color=MUTED, ls="--", lw=1.1, label="No difference (0)"),
        Line2D([], [], color=OCHRE, ls="-", lw=1.6, label="Mean difference"),
    ]
    ax1.legend(handles=legend_handles, frameon=False, fontsize=7.3, loc="upper right", ncol=2, columnspacing=1.2, handletextpad=0.5)
    fig.tight_layout(pad=0.55)
    fig.savefig(fig_dir / "rq2-paired-loss.png", dpi=210, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # 6. Precision-Recall Iso-Dice Landscape (all 25 test patients) + 3 clinical archetypes
    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=210, facecolor=BG_GROUND)
    ax.set_facecolor(BG_PLATE)
    r_grid = np.linspace(0.42, 1.0, 200)
    for d_iso in (0.60, 0.70, 0.80, 0.90, 0.95):
        p_iso = (d_iso * r_grid) / np.maximum(2 * r_grid - d_iso, 1e-6)
        valid = (p_iso > 0.35) & (p_iso <= 1.01)
        ax.plot(r_grid[valid], p_iso[valid], color=RULE_HI, lw=0.8, alpha=0.75)
        if valid.any():
            xi = r_grid[valid][-1]; yi = p_iso[valid][-1]
            ax.text(xi + 0.010, yi, f"D={d_iso:.2f}", fontsize=6.9, color=MUTED, ha="left", va="center")
    ax.plot([0.4, 1.0], [0.4, 1.0], color=RULE, ls="--", lw=0.8)

    for p in m_dic["per_patient"]:
        cid = p["case_id"]
        sz = 24 + 120 * (p["tumor_voxels"] / 60000.0)
        col = STEEL
        if cid == "BRATS_263": col = SAGE
        elif cid == "BRATS_438": col = OCHRE
        elif cid == "BRATS_321": col = SIENNA
        ax.scatter(p["recall"], p["precision"], s=sz, color=col, alpha=0.9, edgecolors=BG_PLATE, lw=0.8, zorder=4)

    by_id = {p["case_id"]: p for p in m_dic["per_patient"]}
    for cid, description, col, tx, ty in [
        ("BRATS_263", "Best", SAGE, 0.75, 0.64),
        ("BRATS_438", "Under-seg", OCHRE, 0.50, 0.77),
        ("BRATS_321", "Over-seg", SIENNA, 0.68, 0.49),
    ]:
        p = by_id[cid]
        label = f"{cid} · {description} ({p['dice']:.3f})\n"
        if cid == "BRATS_263":
            label += "Balanced "
        label += f"P {p['precision']:.0%} / R {p['recall']:.0%}"
        ax.annotate(label, xy=(p["recall"], p["precision"]), xytext=(tx, ty),
                    fontsize=7.6, color=col, arrowprops=dict(arrowstyle="->", color=col, lw=1.0, connectionstyle="arc3,rad=0.08"))

    ax.set_xlim(0.48, 1.09); ax.set_ylim(0.37, 1.03)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("3D Patient Recall", fontsize=8.8); ax.set_ylabel("3D Patient Precision", fontsize=8.8)
    ax.set_title("Precision-Recall Landscape (n = 25 · Soft Dice)", fontsize=9.6, color=INK, pad=6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.5)
    fig.savefig(fig_dir / "pr-landscape.png", dpi=210, facecolor=BG_GROUND, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # Error maps for BRATS_438 (under-seg) and BRATS_321 (over-seg) + BRATS_263 reference (z=70)
    m_dice = load_model("flair_t1gd_dice")
    for cid, out_name in [("BRATS_438", "BRATS_438-error-dark.png"), ("BRATS_321", "BRATS_321-error-dark.png")]:
        labels = np.load(CACHE_DIR / f"{cid}_lbl.npy")
        zi = int(np.argmax((labels > 0).sum(axis=(1, 2))))
        c_im = np.load(CACHE_DIR / f"{cid}_img.npy")[zi, [0, 2]].astype(np.float32)
        c_lb = labels[zi]
        with torch.no_grad():
            pr = (torch.sigmoid(m_dice(torch.from_numpy(c_im)[None].to(DEVICE))) >= 0.5)[0, 0].cpu().numpy()
        fl, gt, pr_r = np.rot90(c_im[0]), np.rot90(c_lb > 0), np.rot90(pr)
        emap = np.zeros_like(gt, dtype=np.uint8)
        emap[(pr_r == 1) & (gt == 1)] = 1; emap[(pr_r == 1) & (gt == 0)] = 2; emap[(pr_r == 0) & (gt == 1)] = 3
        save_square_mri(fig_dir / out_name, fl, overlay=emap, cmap=ERROR_CMAP, vmax_ov=3)

    m_du = load_model(hybrid)
    c_im_263 = np.load(CACHE_DIR / "BRATS_263_img.npy")[40, [0, 2]].astype(np.float32)
    c_lb_263 = np.load(CACHE_DIR / "BRATS_263_lbl.npy")[40]
    with torch.no_grad():
        pr_263 = (torch.sigmoid(m_du(torch.from_numpy(c_im_263)[None].to(DEVICE))) >= 0.5)[0, 0].cpu().numpy()
    save_square_mri(
        fig_dir / "case-263-ref.png", np.rot90(c_im_263[0]),
        contour=np.rot90(c_lb_263 > 0), contour_color="#ffffff",
        contour2=np.rot90(pr_263), contour2_color=OCHRE,
    )


def build_interactive_lab_data(flair_rot: np.ndarray, tumor_rot: np.ndarray, labs_dir: Path):
    print("4/4  Convolution patch, stage inspector and threshold curves")
    ys, xs = np.where(tumor_rot)
    left_idx = int(np.argmin(xs))
    cy = max(5, min(122, int(ys[left_idx])))
    cx = max(5, min(122, int(xs[left_idx])))
    raw_patch = flair_rot[cy - 4 : cy + 5, cx - 4 : cx + 5]
    pmin, pmax = float(raw_patch.min()), float(raw_patch.max())
    norm_patch = np.round(9.0 * (raw_patch - pmin) / (pmax - pmin + 1e-6)).astype(int)

    model = load_model("flair_t1gd_bce_dice")
    thresholds = [round(float(t), 2) for t in np.linspace(0.05, 0.95, 19)]
    thresh_cases = {}
    for cid, slice_i, z_src in [("BRATS_263", 24, 54), ("BRATS_321", 39, 69)]:
        imgs, lbl = cached_patient(cid, [0, 2])
        with torch.no_grad():
            probs_all = torch.sigmoid(model(imgs.to(DEVICE))).squeeze(1).cpu().numpy()
        curve = []
        for t in thresholds:
            sc = score_patient(cid, probs_all >= t, lbl)
            curve.append({"t": t, "dice": round(sc["dice"], 3), "prec": round(sc["precision"], 3), "rec": round(sc["recall"], 3)})
        fl_sl, pr_sl, gt_sl = np.rot90(imgs[slice_i, 0].numpy()), np.rot90(probs_all[slice_i]), np.rot90((lbl[slice_i] > 0).astype(np.float32))
        disp, vmin, vmax = prep_gray(fl_sl)
        fl_u8 = np.clip(255.0 * (disp - vmin) / (vmax - vmin + 1e-6), 0, 255)
        thresh_cases[cid] = {
            "z": z_src, "curve": curve,
            "flair": fl_u8.reshape(64, 2, 64, 2).mean(axis=(1, 3)).round().astype(int).tolist(),
            "prob": (pr_sl.reshape(64, 2, 64, 2).mean(axis=(1, 3)) * 100.0).round().astype(int).tolist(),
            "gt": (gt_sl.reshape(64, 2, 64, 2).mean(axis=(1, 3)) >= 0.5).astype(int).tolist(),
        }

    unet_stages = [
        {"id": "input", "label": "Input MRI", "role": "2 stacked contrasts (FLAIR, T1gd)", "shape": "B × 2 × 128 × 128", "params": 0, "rf": "1 × 1", "note": "Two co-registered axial MRI contrasts supply complementary physics: FLAIR isolates water-rich edema; T1gd highlights blood–brain barrier breakdown."},
        {"id": "enc1", "label": "Encoder 1", "role": "downs[0]: DoubleConv(2 → 16)", "shape": "B × 16 × 128 × 128", "params": 2656, "rf": "5 × 5", "note": "Detects fine borders, lesion intensity jumps, and cortical edges at full 128×128 resolution. Saved in skip_connections before pooling."},
        {"id": "enc2", "label": "Encoder 2", "role": "MaxPool + downs[1]: DoubleConv(16 → 32)", "shape": "B × 32 × 64 × 64", "params": 13952, "rf": "14 × 14", "note": "First 2×2 max pool halves spatial axes and expands receptive field to 14×14 pixels, grouping local rim and edema patches."},
        {"id": "enc3", "label": "Encoder 3", "role": "MaxPool + downs[2]: DoubleConv(32 → 64)", "shape": "B × 64 × 32 × 32", "params": 55552, "rf": "32 × 32", "note": "Mid-level detectors span a quarter of the brain width, integrating enhancing rings with surrounding edematous halos."},
        {"id": "enc4", "label": "Encoder 4", "role": "MaxPool + downs[3]: DoubleConv(64 → 128)", "shape": "B × 128 × 16 × 16", "params": 221696, "rf": "68 × 68", "note": "High-level lesion semantics across half a hemisphere. Saved as the deepest skip tensor before entering the bottleneck."},
        {"id": "bottleneck", "label": "Bottleneck", "role": "MaxPool + DoubleConv(128 → 256) + Dropout2d(0.1)", "shape": "B × 256 × 8 × 8", "params": 885760, "rf": "140 × 140", "note": "Holds 45.6% of all model weights. Each 8×8 neuron sees 140×140 (> full 128×128 slice), enabling left-vs-right hemispheric comparison."},
        {"id": "dec4", "label": "Decoder 4", "role": "upconvs[0] + cat + decoders[0](256 → 128)", "shape": "B × 128 × 16 × 16", "params": 574080, "rf": "Global + 68² skip", "note": "ConvTranspose2d doubles 8² → 16²; concatenating Skip 4 yields 256 channels, fused by decoders[0] back to 128."},
        {"id": "dec3", "label": "Decoder 3", "role": "upconvs[1] + cat + decoders[1](128 → 64)", "shape": "B × 64 × 32 × 32", "params": 143680, "rf": "Global + 32² skip", "note": "Restores 32×32 resolution and refines coarse semantic blobs into anatomical tumor shape via Skip 3."},
        {"id": "dec2", "label": "Decoder 2", "role": "upconvs[2] + cat + decoders[2](64 → 32)", "shape": "B × 32 × 64 × 64", "params": 36000, "rf": "Global + 14² skip", "note": "Sharpens lesion margins at 64×64 resolution by blending semantic confidence with Skip 2 edge maps."},
        {"id": "dec1", "label": "Decoder 1", "role": "upconvs[3] + cat + decoders[3](32 → 16)", "shape": "B × 16 × 128 × 128", "params": 9040, "rf": "Global + 5² skip", "note": "Full-resolution 128×128 features uniting global brain context with exact native-resolution Skip 1 contours."},
        {"id": "head", "label": "1×1 Head", "role": "final_conv: Conv2d(16 → 1, kernel=1)", "shape": "B × 1 × 128 × 128", "params": 17, "rf": "Per-pixel linear", "note": "Just 17 parameters (16 weights + 1 bias). Projects each pixel's 16-D decoder feature vector into one raw tumor logit z(y, x)."},
    ]

    if sum(stage["params"] for stage in unet_stages) != sum(p.numel() for p in model.parameters()):
        raise ValueError("Inspector parameter counts disagree with the loaded U-Net")
    js_path = labs_dir / "lab_data.js"
    js_path.write_text(
        "window.UNET_LAB_DATA = " + json.dumps({"convPatch": norm_patch.tolist(), "threshCases": thresh_cases, "unetStages": unet_stages}, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )


def generate(fig_dir: Path = FIG_DIR, labs_dir: Path = LABS_DIR):
    for folder in (fig_dir / "BRATS_263", fig_dir / "unet_stages", labs_dir):
        folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 3))
    build_chapter1_assets(fig_dir)
    flair, tumor = build_chapter2_and_3_assets(fig_dir)
    build_chapter4_and_5_plots(fig_dir)
    build_interactive_lab_data(flair, tumor, labs_dir)


if __name__ == "__main__":
    generate()
