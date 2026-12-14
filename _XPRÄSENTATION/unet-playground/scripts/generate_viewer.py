"""Reproduce the BRATS_263 data embedded in both WebGL views. Requires VTK."""

import argparse
import base64
import gzip
import json

import nibabel as nib
import numpy as np
import torch
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import vtkSurfaceNets3D

from generate_assets import CACHE_DIR, DATA_ROOT, LABS_DIR, load_model, run_record
from dataset import load_patient_nifti
from evaluation import score_patient

CASE = "BRATS_263"
RUN = "flair_t1gd_bce_dice"


def volumes():
    """Match the raw MRI, historical cache precision and held-out prediction."""
    scan = nib.load(DATA_ROOT / "imagesTr" / f"{CASE}.nii.gz")
    labels = nib.load(DATA_ROOT / "labelsTr" / f"{CASE}.nii.gz")
    if not np.array_equal(scan.affine, labels.affine) or not np.array_equal(scan.affine, np.eye(4)):
        raise ValueError("The viewer expects aligned 1 mm RAS+ scans.")
    flair = np.asarray(scan.dataobj[..., 0], dtype=np.float32)
    expert = np.asarray(labels.dataobj, dtype=np.uint8)
    if not np.array_equal(flair, flair.astype(np.uint16)):
        raise ValueError("FLAIR cannot be stored losslessly as uint16.")

    cfg = run_record(RUN, "config.json")
    start, stop = cfg["slice_range"]
    image, target = load_patient_nifti(DATA_ROOT, CASE, (start, stop), cfg["image_size"])
    cached = np.load(CACHE_DIR / f"{CASE}_img.npy")
    np.testing.assert_array_equal(image.astype(cached.dtype), cached)
    np.testing.assert_array_equal(target, np.load(CACHE_DIR / f"{CASE}_lbl.npy"))
    inputs = torch.from_numpy(cached[:, cfg["modality_indices"]].astype(np.float32))
    model = load_model(RUN)
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in inputs.split(8)])
        mask = (torch.sigmoid(logits)[:, 0] >= cfg["threshold"]).numpy()
    records = run_record(RUN, "test_metrics.json")["per_patient"]
    if score_patient(CASE, mask, target) != next(p for p in records if p["case_id"] == CASE):
        raise ValueError("Viewer prediction differs from the saved patient results.")
    return flair, expert, mask.transpose(1, 2, 0), scan.affine, start, stop


def surfaces(labels, names, limit, spacing=(1., 1., 1.), origin=(0., 0., 0.)):
    """Extract shared tissue interfaces and orient each closed surface outwards."""
    grid = vtkImageData()
    padded = np.pad(labels.astype(np.uint8), 1)
    grid.SetDimensions(*padded.shape)
    grid.SetOrigin(*(np.subtract(origin, spacing)))
    grid.SetSpacing(*spacing)
    grid.GetPointData().SetScalars(numpy_to_vtk(padded.ravel(order="F"), deep=True))
    nets = vtkSurfaceNets3D()
    nets.SetInputData(grid)
    for i in range(len(names)):
        nets.SetValue(i, i + 1)
    nets.SetOutputMeshTypeToTriangles()
    nets.SetTriangulationStrategyToMinEdge()
    nets.AutomaticSmoothingConstraintsOff()
    nets.SetConstraintStrategyToConstraintDistance()
    nets.SetConstraintDistance(limit)
    nets.GetSmoother().SetNumberOfIterations(10)
    nets.Update()
    mesh = nets.GetOutput()
    points = vtk_to_numpy(mesh.GetPoints().GetData())
    indices = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    boundary = vtk_to_numpy(mesh.GetCellData().GetArray("BoundaryLabels"))
    for k, name in enumerate(names, 1):
        faces = np.vstack((indices[boundary[:, 0] == k], indices[boundary[:, 1] == k, ::-1]))
        ids, local = np.unique(faces.ravel(), return_inverse=True)
        vertices = points[ids].astype("<f4")
        triangles = local.reshape(-1, 3).astype("<u4")
        a, b, c = vertices[triangles].astype(np.float64).transpose(1, 0, 2)
        if (a * np.cross(b, c)).sum() < 0:
            triangles = triangles[:, ::-1]
        yield name, vertices, triangles


def build_payload():
    torch.set_num_threads(min(torch.get_num_threads(), 3))
    flair, expert, prediction, affine, start, stop = volumes()
    n, model_n = flair.shape[0], prediction.shape[0]
    # Bilinear resize with align_corners=False maps pixel centers with this offset.
    spacing = np.array([n / model_n, n / model_n, 1.])
    origin = (spacing - 1) / 2 + [0, 0, start]
    meshes, raw = {}, bytearray()
    for group in (
        surfaces(flair > 0, ["brain"], 0.395),
        surfaces(expert, ["edema", "non_enh", "enhancing"], 0.02),
        surfaces(prediction, ["pred"], 0.39, spacing, origin),
    ):
        for name, vertices, faces in group:
            meshes[name] = dict(n_v=len(vertices), n_f=len(faces))
            raw.extend(vertices.tobytes())
            raw.extend(faces.tobytes())
    # Axial display order is z, descending y, ascending x.
    for volume in (flair[:, :, start:stop].astype("<u2"), expert[:, :, start:stop], prediction.astype("uint8")):
        raw.extend(volume[:, ::-1, :].transpose(2, 1, 0).tobytes())
    return dict(
        case_id=CASE, affine=affine.tolist(), center=np.argwhere(flair > 0).mean(0).round(5).tolist(),
        peak_z=int((expert > 0).sum((0, 1)).argmax()), first_z=start, last_z=stop - 1,
        n=n, model_n=model_n, window=np.percentile(flair[flair > 0], [1, 99.5]).tolist(),
        meshes=meshes, bytes=len(raw),
        payload=base64.b64encode(gzip.compress(bytes(raw), compresslevel=5, mtime=0)).decode("ascii"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace the embedded data after validation")
    args = parser.parse_args()
    path = LABS_DIR / "viewer3d.html"
    source = path.read_text()
    marker = "const MRI = "
    if source.count(marker) != 1:
        raise ValueError("Expected one MRI declaration in viewer3d.html")
    prefix, body = source.split(marker)
    old, end, suffix = body.partition(";")
    json.loads(old)
    new = json.dumps(build_payload(), separators=(",", ":"))
    if new == old:
        print("Verified the BRATS_263 viewer data, prediction and five surface meshes.")
    elif args.write:
        path.write_text(prefix + marker + new + end + suffix)
        print("Updated viewer3d.html. Run quarto render to embed the new data.")
    else:
        raise SystemExit("Recomputed viewer payload differs. No files changed.")


if __name__ == "__main__":
    main()
