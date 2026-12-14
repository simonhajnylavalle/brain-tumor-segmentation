"""
Compare your self-made 2D U-Net RQ1 results against downloaded nnU-Net v2 Colab results.

ISOLATION NOTICE:
  This script lives inside `_nnunet_benchmark/` and is completely separate from the
  self-made U-Net codebase in the project root. It only READS `_runs/*/test_metrics.json`
  and downloaded nnU-Net JSON files in `_nnunet_benchmark/results/`.

Usage:
  1. Download `nnunet_rq1_results_<config>_<trainer>.json` from Google Drive into
     `_nnunet_benchmark/results/`.
  2. Run:
       python3 _nnunet_benchmark/compare_results.py
     or specify one or more result files explicitly:
       python3 _nnunet_benchmark/compare_results.py _nnunet_benchmark/results/nnunet_rq1_results_2d_nnUNetTrainer_100epochs.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BENCHMARK_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BENCHMARK_DIR.parent
RUNS_DIR = PROJECT_DIR / "_runs"
RESULTS_DIR = BENCHMARK_DIR / "results"

CONDITIONS = [
    ("t1gd", "T1gd", "t1gd_bce_dice"),
    ("flair", "FLAIR", "flair_bce_dice"),
    ("flair_t1gd", "FLAIR + T1gd", "flair_t1gd_bce_dice"),
]


def load_custom_rq1() -> dict[str, dict]:
    custom: dict[str, dict] = {}
    for key, _, run_folder in CONDITIONS:
        p = RUNS_DIR / run_folder / "test_metrics.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing self-made U-Net metrics: {p}")
        custom[key] = json.loads(p.read_text(encoding="utf-8"))
    return custom


def fmt_mean_std(d: dict, metric: str) -> str:
    return f"{d[f'{metric}_mean']:.4f} ± {d[f'{metric}_std']:.4f}"


def print_comparison(custom: dict[str, dict], nnunet_payload: dict, source_path: Path) -> None:
    cfg = nnunet_payload.get("config", "?")
    trainer = nnunet_payload.get("trainer", "?")
    checkpoint = nnunet_payload.get("checkpoint", "checkpoint_final.pth")
    runs = nnunet_payload.get("runs", {})

    print("=" * 102)
    print(f"RQ1 COMPARISON: Self-Made 2D U-Net vs. nnU-Net v2 ({cfg} | {trainer} | {checkpoint})")
    print(f"Source: {source_path}")
    print("=" * 102)

    header = (
        f"{'Modalities':<14} | {'Custom 2D U-Net':<18} | "
        f"{'nnU-Net (Matched 128)':<22} | {'Δ Matched':>9} | "
        f"{'nnU-Net (Native 3D)':<22} | {'Small (C -> N)':<15}"
    )
    print(header)
    print("-" * len(header))

    for key, label, _ in CONDITIONS:
        c = custom[key]
        if key not in runs:
            print(f"{label:<14} | {fmt_mean_std(c, 'dice'):<18} | {'(not run)':<22} | {'-':>9} | {'-':<22} | {'-':<15}")
            continue
        nm = runs[key]["matched_grid_128_z30_125"]
        nn = runs[key]["native_full_3d"]
        delta = nm["dice_mean"] - c["dice_mean"]
        small_cmp = f"{c['small_tumor_dice']:.3f} -> {nm['small_tumor_dice']:.3f}"
        print(
            f"{label:<14} | {fmt_mean_std(c, 'dice'):<18} | "
            f"{fmt_mean_std(nm, 'dice'):<22} | {delta:>+9.4f} | "
            f"{fmt_mean_std(nn, 'dice'):<22} | {small_cmp:<15}"
        )

    print("\nSubregion Recall (Matched 128x128, z=30..124) — Custom -> nnU-Net:")
    for key, label, _ in CONDITIONS:
        if key not in runs:
            continue
        cs = custom[key]["subregion_recall_mean"]
        ns = runs[key]["matched_grid_128_z30_125"]["subregion_recall_mean"]
        parts = [f"{r}: {cs[r]:.3f} -> {ns[r]:.3f} ({ns[r] - cs[r]:+.3f})" for r in ("edema", "non_enhancing", "enhancing")]
        print(f"  {label:<14} | " + " | ".join(parts))

    # Print Markdown table ready to paste into slides/README
    print("\nMarkdown Table (Matched 128x128, z=30..124 evaluation grid):")
    print("| Modalities | Custom 2D U-Net Dice | nnU-Net Dice (Matched) | Δ Dice | nnU-Net Dice (Native 240³) | Small-Tumor Dice (Custom → nnU-Net) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for key, label, _ in CONDITIONS:
        c = custom[key]
        if key not in runs:
            continue
        nm = runs[key]["matched_grid_128_z30_125"]
        nn = runs[key]["native_full_3d"]
        delta = nm["dice_mean"] - c["dice_mean"]
        print(
            f"| {label} | {c['dice_mean']:.4f} ± {c['dice_std']:.4f} | "
            f"{nm['dice_mean']:.4f} ± {nm['dice_std']:.4f} | {delta:+.4f} | "
            f"{nn['dice_mean']:.4f} ± {nn['dice_std']:.4f} | "
            f"{c['small_tumor_dice']:.4f} → {nm['small_tumor_dice']:.4f} |"
        )
    print()


def plot_comparison(custom: dict[str, dict], nnunet_payload: dict, out_path: Path) -> None:
    cfg = nnunet_payload.get("config", "nnunet")
    trainer = nnunet_payload.get("trainer", "")
    runs = nnunet_payload.get("runs", {})

    available = [(k, lbl) for k, lbl, _ in CONDITIONS if k in runs]
    if not available:
        return

    labels = [lbl for _, lbl in available]
    custom_means = [custom[k]["dice_mean"] for k, _ in available]
    custom_stds = [custom[k]["dice_std"] for k, _ in available]
    nn_matched_means = [runs[k]["matched_grid_128_z30_125"]["dice_mean"] for k, _ in available]
    nn_matched_stds = [runs[k]["matched_grid_128_z30_125"]["dice_std"] for k, _ in available]
    nn_native_means = [runs[k]["native_full_3d"]["dice_mean"] for k, _ in available]
    nn_native_stds = [runs[k]["native_full_3d"]["dice_std"] for k, _ in available]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    b1 = ax.bar(x - w, custom_means, w, yerr=custom_stds, capsize=4, label="Self-made 2D U-Net (128², z30..124)", color="#1E477A")
    b2 = ax.bar(x, nn_matched_means, w, yerr=nn_matched_stds, capsize=4, label=f"nnU-Net {cfg} (Matched 128², z30..124)", color="#1F7A5C")
    b3 = ax.bar(x + w, nn_native_means, w, yerr=nn_native_stds, capsize=4, label=f"nnU-Net {cfg} (Native 240×240×155)", color="#D49522")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylabel("Mean 3D Patient Dice (n = 25 test patients)")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"RQ1 Modality Ablation: Self-made 2D U-Net vs. nnU-Net v2 ({cfg} · {trainer})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved comparison plot -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare self-made RQ1 U-Net runs against nnU-Net v2 results.")
    parser.add_argument("result_files", nargs="*", help="Path(s) to downloaded nnunet_rq1_results_*.json files.")
    args = parser.parse_args()

    if args.result_files:
        paths = [Path(p) for p in args.result_files]
    else:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        paths = sorted(RESULTS_DIR.glob("nnunet_rq1_results_*.json"))

    if not paths:
        sys.exit(
            f"No nnU-Net result files found in {RESULTS_DIR}.\n"
            "Download `nnunet_rq1_results_<config>_<trainer>.json` from Google Drive into "
            f"`{RESULTS_DIR}` and re-run."
        )

    custom = load_custom_rq1()
    for p in paths:
        payload = json.loads(p.read_text(encoding="utf-8"))
        print_comparison(custom, payload, p)
        plot_path = p.with_name(f"plot_{p.stem}.png")
        plot_comparison(custom, payload, plot_path)


if __name__ == "__main__":
    main()
