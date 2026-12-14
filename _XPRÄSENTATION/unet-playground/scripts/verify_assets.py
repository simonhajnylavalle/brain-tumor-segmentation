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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="Compare temporary PNGs and lab data")
    parser.add_argument("--rescore", action="store_true", help="Run all five saved checkpoints on the test split")
    args = parser.parse_args()
    refs = check_files()
    if args.recompute:
        recompute(refs)
    if args.rescore:
        rescore()
