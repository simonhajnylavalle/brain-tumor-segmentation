"""Check the slide inventory and offline embeds. Optionally rebuild or rescore in isolation."""

import argparse
import base64
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

DECK = Path(__file__).resolve().parents[1]
ROOT = DECK.parents[1]
FIGURES = ROOT / "_figures"


def inventory(folder):
    return {p.relative_to(folder) for p in folder.rglob("*")
            if p.is_file() and p.name != "README.md" and not p.name.startswith(".")}


def check_files():
    index = (DECK / "index.qmd").read_text()
    includes = re.findall(r"{{<\s*include\s+(\S+)\s*>}}", index)
    source = "\n".join([index, *((DECK / inc).read_text() for inc in includes)])
    refs = {Path(name) for name in re.findall(r'src="\.\./\.\./_figures/([^"]+)"', source)}
    stored = inventory(FIGURES)
    if not refs or refs != stored:
        raise SystemExit(f"Missing images: {sorted(refs - stored)}\nUnused files: {sorted(stored - refs)}")
    preview = DECK / "rendered/index.html"
    page = preview if preview.is_file() else ROOT / "docs/index.html"
    html = page.read_bytes()
    for name in sorted(refs):
        if base64.b64encode((FIGURES / name).read_bytes()) not in html:
            raise SystemExit(f"Missing or outdated embedded image: {name}")
    lab = (DECK / "labs/lab_data.js").read_bytes().strip()
    viewer = (DECK / "labs/viewer3d.html").read_bytes()
    payload = next(line.strip() for line in viewer.splitlines() if b"const MRI = " in line)
    if lab not in html or payload not in html:
        raise SystemExit("Embedded lab or viewer data differ from the sources. Run quarto render.")
    print(f"Verified {len(refs)} referenced images, lab data and 3D payload in {page.relative_to(ROOT)}.")
    return refs


def recompute(refs):
    from generate_assets import generate

    with TemporaryDirectory() as temp:
        images, labs = Path(temp) / "images", Path(temp) / "labs"
        generate(images, labs)
        if inventory(images) != refs:
            raise SystemExit(f"Generated inventory differs: {sorted(inventory(images) ^ refs)}")
        changed = [str(p) for p in sorted(refs) if (images / p).read_bytes() != (FIGURES / p).read_bytes()]
        if (labs / "lab_data.js").read_bytes() != (DECK / "labs/lab_data.js").read_bytes():
            changed.append("labs/lab_data.js")
        if changed:
            raise SystemExit(f"Byte differences detected: {', '.join(changed)}")
    print("Recomputed PNGs and lab data match byte for byte.")


def rescore():
    import torch
    from generate_assets import RUN_NAMES, cached_patient, load_model, read_metrics, run_record
    from evaluation import score_patient

    torch.set_num_threads(min(3, torch.get_num_threads()))
    test_ids = json.loads((ROOT / "splits_150_seed42.json").read_text())["test"]
    for name in RUN_NAMES:
        cfg = run_record(name, "config.json")
        metrics = read_metrics(name, test_ids)
        model = load_model(name)
        with torch.inference_mode():
            for saved in metrics["per_patient"]:
                case = saved["case_id"]
                images, labels = cached_patient(case, cfg["modality_indices"])
                logits = torch.cat([model(batch) for batch in images.split(8)])
                mask = (torch.sigmoid(logits)[:, 0] >= cfg["threshold"]).numpy()
                if score_patient(case, mask, labels) != saved:
                    raise SystemExit(f"Patient score differs: {name} / {case}")
        print(f"{name}: {len(test_ids)} patients verified, mean Dice {metrics['dice_mean']:.5f}", flush=True)


def paired_interval():
    """Resample test patients, keeping each patient's two loss scores paired."""
    import numpy as np

    ids = json.loads((ROOT / "splits_150_seed42.json").read_text())["test"]

    def scores(run):
        rows = json.loads((ROOT / "_runs" / run / "test_metrics.json").read_text())["per_patient"]
        by_id = {row["case_id"]: row["dice"] for row in rows}
        if len(rows) != len(by_id) or sorted(by_id) != sorted(ids):
            raise ValueError(f"{run} must contain one score per test patient")
        return np.array([by_id[case] for case in ids])

    points = 100 * (scores("flair_t1gd_dice") - scores("flair_t1gd_bce_dice"))
    draws = np.random.default_rng(42).choice(points, size=(100_000, len(ids)), replace=True)
    low, high = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    print(f"Soft Dice minus hybrid on {len(ids)} patients: {points.mean():+.2f} points, "
          f"paired bootstrap 95% CI [{low:+.2f}, {high:+.2f}]")


def check_full_volume():
    """Check how slice coverage and in-plane resolution affect the saved Soft Dice result."""
    import nibabel as nib
    import numpy as np
    import torch
    from torch.nn.functional import interpolate
    from generate_assets import CACHE_DIR, DATA_ROOT, load_model, read_metrics, run_record
    from dataset import preprocess_patient
    from evaluation import score_patient

    torch.set_num_threads(min(3, torch.get_num_threads()))
    run = "flair_t1gd_dice"
    cfg = run_record(run, "config.json")
    model = load_model(run)
    ids = json.loads((ROOT / "splits_150_seed42.json").read_text())["test"]
    kept = slice(*cfg["slice_range"])
    scores = []
    with torch.inference_mode():
        for row in read_metrics(run, ids)["per_patient"]:
            case = row["case_id"]
            scan = nib.load(DATA_ROOT / "imagesTr" / f"{case}.nii.gz")
            truth = nib.load(DATA_ROOT / "labelsTr" / f"{case}.nii.gz")
            labels = np.asarray(truth.dataobj, dtype=np.uint8)
            images, masks = preprocess_patient(np.asarray(scan.dataobj, dtype=np.float32),
                                               labels, (0, labels.shape[2]), cfg["image_size"])

            # Match the historical cache precision and verify the original 95 planes.
            cached = np.load(CACHE_DIR / f"{case}_img.npy", mmap_mode="r")
            images = images.astype(cached.dtype, copy=False)
            np.testing.assert_array_equal(images[kept], cached)
            inputs = torch.from_numpy(images[:, cfg["modality_indices"]].astype(np.float32))
            probs = torch.cat([model(batch) for batch in inputs.split(8)]).sigmoid()
            pred = (probs[:, 0] >= cfg["threshold"]).numpy()
            original = score_patient(case, pred[kept], masks[kept])
            if original != row:
                raise ValueError(f"Could not reproduce the published scores for {case}")

            # Resize probabilities before thresholding. Leave the native labels untouched.
            restored = interpolate(probs, size=labels.shape[:2], mode="bilinear", align_corners=False)
            native = (restored[:, 0] >= cfg["threshold"]).numpy()
            scores.append([original["dice"], score_patient(case, pred, masks)["dice"],
                           score_patient(case, native, labels.transpose(2, 0, 1))["dice"]])

    for grid, mean in zip(("128×128×95 (original)", "128×128×155", "240×240×155"), np.mean(scores, axis=0)):
        print(f"{grid}: mean whole-tumor Dice {mean:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="Compare temporary PNGs and lab data")
    parser.add_argument("--rescore", action="store_true", help="Run all five saved checkpoints on the test split")
    parser.add_argument("--interval", action="store_true", help="Resample paired loss scores using NumPy")
    parser.add_argument("--full-volume", action="store_true", help="Check Soft Dice on all 155 slices")
    args = parser.parse_args()
    refs = check_files()
    if args.recompute:
        recompute(refs)
    if args.rescore:
        rescore()
    if args.interval:
        paired_interval()
    if args.full_volume:
        check_full_volume()
