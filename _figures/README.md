# Where the 38 presentation figures come from

The deck reads these PNGs directly. [generate_assets.py](../_XPRÄSENTATION/unet-playground/scripts/generate_assets.py) builds them from MRI scans, expert labels, saved weights and run records. Each row below links to the slide that uses the image. The inspector loads the bottleneck twice and reuses one file.

## Scans and preprocessing

[`build_chapter1_assets()`](../_XPRÄSENTATION/unet-playground/scripts/generate_assets.py#L175) reads `_datasets/imagesTr/BRATS_263.nii.gz` and the matching file in `labelsTr/`. The images in this table are under `BRATS_263/` except for the cover.

| Slide | PNG files | Computation |
| --- | --- | --- |
| [Opening](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/opening) | `cover-hero.png` | FLAIR at z = 54 with the three tissue labels and a contour around all positive labels. |
| [MRI and labels](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/target) | `flair.png`, `t1w.png`, `t1gd.png`, `t2w.png`, `expert.png`, `whole-tumor.png` | Native channels 0–3 on the same plane, expert labels, then a binary mask from labels > 0. |
| [Slice range](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/sampling) | `sagittal-range.png`, `flair-z30.png`, `flair-z54.png`, `flair-z70.png`, `flair-z124.png` | Sagittal plane with most labeled voxels and the four named axial slices. Native tumor area peaks at z = 70. |
| [Splitting](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/split) | `adjacent-slices.png` | Adjacent planes z = 53, 54 and 55 from one patient illustrate why the split is by patient. |
| [Normalization](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/normalize) | `norm-histogram.png` | Positive FLAIR voxels across the whole scan supply the mean and standard deviation. Both panels mark voxel (69, 71, 54). |
| [Augmentation](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/augment) | `augment-grid.png` | Fixed flips and illustrative intensity jitter on cached slice 24. The display exaggerates the shift with 1.12× + 0.14. [Training](../dataset.py#L164) samples a scale of 0.9–1.1 and a shift of −0.1 to +0.1. |

## What the model sees

[`build_chapter2_and_3_assets()`](../_XPRÄSENTATION/unet-playground/scripts/generate_assets.py#L344) loads `_runs/flair_t1gd_bce_dice/best_model.pt`. It passes FLAIR and T1gd from cached BRATS_263 slice 24 (z = 54) through [UNet.forward](../unet.py#L81) in evaluation mode. Forward hooks capture the activations before in-place operations can overwrite them.

| Slide | PNG files | Computation |
| --- | --- | --- |
| [BatchNorm](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/batchnorm) and [ReLU](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/relu) | `BRATS_263/batchnorm-shift.png`, `BRATS_263/relu-before-after.png` | First convolution and BatchNorm, channels 0–7 over nonzero FLAIR pixels. ReLU shows channel 0 before and after clipping at zero. |
| [Why a 2D U-Net?](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/why-unet) | `unet_stages/input_flair.png`, `enc1.png`, `bottleneck.png`, `dec1.png`, `probs.png` | Five views from the same forward pass as the inspector below. The input and probability maps include the expert contour for display. |
| [U-Net inspector](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/unet-shape) | `unet_stages/input_flair.png`, `enc1.png`–`enc4.png`, `bottleneck.png`, `dec4.png`–`dec1.png`, `probs.png` | `pick_best_channel()` selects a display channel by standardized mean contrast inside versus outside the expert mask. Only the two MRI channels enter the model. The head displays sigmoid probabilities. |
| [Output head](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/head-params) and [threshold](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/logits-sigmoid) | `unet_stages/logits.png`, `BRATS_263/logit-to-mask.png` | Final 1×1 convolution, sigmoid and probability ≥ 0.5, with the expert contour for comparison. |

## Curves, ablations and errors

[`build_chapter4_and_5_plots()`](../_XPRÄSENTATION/unet-playground/scripts/generate_assets.py#L484) reads [the fixed split](../splits_150_seed42.json) and `_runs/<run>/`. [train.py](../train.py) records the epoch history and saves the weights at peak mean validation Dice. [evaluation.py](../evaluation.py) computes `score_patient()` over each retained 3D stack, then `summarize_patients()` gives each patient equal weight.

| Slide | PNG files | Inputs and calculation |
| --- | --- | --- |
| [Learning](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/cosine-lr) | `cosine-dynamics.png` | Hybrid `config.json` defines the cosine schedule. `history.json` supplies recorded rates, losses and the best validation epoch (4, Dice 0.83365). |
| [Checkpoints](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/checkpoint) | `val-curves-all.png` | Each line plots `val_dice` in one of the five histories. Circles mark the first maximum. |
| [RQ1](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/modalities) | `rq1-subregions.png` | The three `*_bce_dice` runs supply whole-tumor Dice and recall per tissue from `test_metrics.json` for 25 test patients. The **axis percentages** (62.5%, 17.1%, 20.4%) use pooled tumor voxels across **all 150** cached label stacks in `tissue_percentages()`. |
| [RQ2](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/loss-results) | `rq2-paired-loss.png` | Match the three `flair_t1gd_*` runs by patient ID. Multiply each Soft Dice minus comparator difference by 100. Mean gains are +0.62 points over hybrid (14/25) and +2.21 over BCE (20/25). |
| [3D reference](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/mri-3d) | `case-263-ref.png` | Hybrid checkpoint, cached index 40 (z = 70). This static fallback is replaced by a synchronized canvas while the viewer runs. |
| [Errors](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/errors) | `pr-landscape.png`, `BRATS_438-error-dark.png`, `BRATS_321-error-dark.png` | `flair_t1gd_dice` supplies precision and recall for 25 patients. Threshold its predictions at 0.5 on the largest labeled cached plane of each case (z = 59 and 69). Teal, red and blue mark true positives, false positives and false negatives. |

## Interactive data

- `build_interactive_lab_data()` writes the 9×9 FLAIR patch, inspector metadata and precomputed threshold examples to [lab_data.js](../_XPRÄSENTATION/unet-playground/labs/lab_data.js). The stage descriptions are authored teaching notes.
- [generate_viewer.py](../_XPRÄSENTATION/unet-playground/scripts/generate_viewer.py) reconstructs the native FLAIR, expert labels and hybrid prediction for both 3D views. It verifies the cache against the original scan, scores the prediction and builds five meshes with VTK Surface Nets. The payload lives inside [viewer3d.html](../_XPRÄSENTATION/unet-playground/labs/viewer3d.html).

## Worked examples

The [dataset slide](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/target) reads the same voxel from the two original NIfTI arrays, before normalization, resizing or display rotation. In the channel order given by `dataset.json`, `raw_img[70, 110, 54, :]` is `(886, 931, 1418, 773)`. The corresponding `raw_lbl[70, 110, 54]` is 3, so the binary target is 1.

The [one-pixel example](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/chain-rule) and [two windows](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/backprop-conv) use small illustrative values. [`initGradientLabs()`](../_XPRÄSENTATION/unet-playground/labs/labs.html) draws the loss curve and tracks the factors in each multiplication. This single-channel example feeds a filter directly into BCE to isolate the chain rule. The trained network uses a 1 × 1 output head after the decoder.

To reproduce the arithmetic, run this in Python with PyTorch. Window A uses the first three columns. Window B uses the last three. The gradient of the mean loss includes a factor of ½.

```python
import torch
from torch.nn import functional as F

x = torch.tensor([[[[0., 0., 3., 0.], [1., 2., 1., 0.], [0., 0., 0., 0.]]]], requires_grad=True)
w = torch.tensor([[[[0., .5, 0.], [-1., .5, 0.], [0., 0., 0.]]]], requires_grad=True)
z = F.conv2d(x, w)
losses = F.binary_cross_entropy_with_logits(z, torch.tensor([[[[1., 0.]]]]), reduction="none")
grad_a, = torch.autograd.grad(losses[..., 0].sum(), w, retain_graph=True)
losses.mean().backward()
print(grad_a[0, 0, 1, 1].item())  # -1.0 for pixel A
print(w.grad[0, 0, 1, 1].item())  # -0.25 for the shared weight
print(x.grad[0, 0, 1, 1].item())  # -0.375 for the input value 2
```

## The two closing slides

[Why a 2D U-Net?](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/why-unet) follows [the actual model](../unet.py#L81). The second 3 × 3 convolution of each encoder block and the bottleneck maps C channels to C channels. Its multiply–accumulate count per slice is `9 × H × W × C²`. The spatial sides are 128, 64, 32, 16 and 8. The corresponding channel counts are 16, 32, 64, 128 and 256. Each of those five convolutions uses 37,748,736 multiply–accumulates. This count excludes other layers and memory transfers.

For the theoretical receptive field, start with size 1 and spacing 1. Each 3 × 3 convolution adds twice the current spacing to the size. Each 2 × 2 pooling step adds the current spacing and then doubles it. This gives sizes 5, 14, 32, 68 and 140, including padding. The last decoder concatenates 16 channels from the first encoder block and 16 upsampled channels before applying its own two convolutions.

[Limitations and next steps](https://simonhajnylavalle.github.io/brain-tumor-segmentation/#/takeaways) uses the paired difference between Soft Dice and hybrid. [`paired_interval()`](../_XPRÄSENTATION/unet-playground/scripts/verify_assets.py) matches the saved test scores by patient and takes 100,000 bootstrap samples of 25 patients with replacement (seed 42). The mean difference is +0.62 Dice percentage points. The 2.5th and 97.5th percentiles are −0.03 and +1.30 points. This measures patient sampling uncertainty for the two fitted models. It excludes variability across training seeds and splits.

Run this from the project root with NumPy and the published records.

```sh
python3 _XPRÄSENTATION/unet-playground/scripts/verify_assets.py --interval
```

The speaker notes also describe a **post hoc sensitivity check** on the same 25 patients with the same Soft Dice checkpoint. With the original scans, cache and weights available, run the command below. It verifies each published score before extending inference to all 155 slices. The model always takes 128 × 128 inputs. The last row uses bilinear interpolation of the output probabilities before thresholding at 0.5 against the original masks.

```sh
python3 _XPRÄSENTATION/unet-playground/scripts/verify_assets.py --full-volume
```

| Scoring grid | Mean whole-tumor Dice |
| --- | ---: |
| 128 × 128 × 95, original protocol | 0.8392 |
| 128 × 128 × 155, all slices | 0.8248 |
| 240 × 240 × 155, original masks | 0.8341 |

The [BraTS 2020 ranking](https://www.med.upenn.edu/cbica/brats2020/rankings.html) and [winning team's report](https://arxiv.org/abs/2011.00848) supply the external reference. The challenge used its own test cohort. The local nnU-Net v2 benchmark remains unrun.

## Verify without changing the presentation

Run from the project root. The first command uses only the Python standard library. It checks for missing or unused files and compares the PNGs and both interactive data sets with the offline HTML.

```sh
python3 _XPRÄSENTATION/unet-playground/scripts/verify_assets.py
```

The [five compact U-Net runs](../_runs/) include the original settings, epoch histories and patient scores. Deeper checks additionally require the local MRI data in `_datasets/`, the original `.cache_128_z30_125/` and the corresponding `best_model.pt` files in `_runs/`. The first command rebuilds the PNGs and lab data in a temporary folder. The second runs all five checkpoints on the 25 test patients. The third compares the 3D payload and requires VTK.

```sh
python3 _XPRÄSENTATION/unet-playground/scripts/verify_assets.py --recompute
python3 _XPRÄSENTATION/unet-playground/scripts/verify_assets.py --rescore
python3 _XPRÄSENTATION/unet-playground/scripts/generate_viewer.py
```

The reference environment uses Python 3.13.12, PyTorch 2.15.0 on CPU, NumPy 2.4.4, nibabel 5.5.0, Matplotlib 3.10.8, Avenir Next and VTK 9.6.1. Fonts, rendering libraries and compression versions can change the bytes. The historical cache stores MRI as float16, converted to float32 for inference. [cache.py](../cache.py) now writes new MRI stacks as float32. Keep the original cache for exact reproduction.

To deliberately replace the PNGs and lab data, run `python3 scripts/generate_assets.py` from [the Quarto folder](../_XPRÄSENTATION/unet-playground/). Only a change to the 3D data needs `python3 scripts/generate_viewer.py --write`. After either change run `quarto render`, then `python3 scripts/verify_assets.py`. The optional gallery in [visualize.py](../visualize.py) writes separately to `_exports/gallery/`.
