# Planned extension — nnU-Net v2 comparison

**Status — infrastructure only.** The nnU-Net benchmark has not been run. There are no nnU-Net predictions, timings or scores to report. The [five completed experiments](../README.md#five-completed-experiments) all used the compact 2D U-Net.

## What this would test

RQ1 asks whether combining FLAIR and T1gd improves whole-tumor segmentation over either input alone. Repeating those three conditions with a second segmentation pipeline would test whether the same pattern holds for nnU-Net v2.

The notebook would reuse the [fixed split](../splits_150_seed42.json) of 100 training, 25 validation and 25 test patients and the binary target `labels > 0`. The compact model and nnU-Net use different preprocessing and training procedures. A comparison would therefore measure the two pipelines as a whole.

## Prepared files

| File | Purpose |
| --- | --- |
| [prepare_colab_bundle.py](prepare_colab_bundle.py) | Reads local scans, the split and the three compact U-Net reference runs. Packages FLAIR, T1gd and masks for the proposed experiment. |
| [nnunet_rq1_colab.ipynb](nnunet_rq1_colab.ipynb) | Sets up three modality conditions, assigns fold 0 to the original training and validation split, and provides cells for training, prediction and evaluation. |
| [compare_results.py](compare_results.py) | Would compare a future nnU-Net results JSON with the [compact U-Net records](../_runs/). |

The compact U-Net training code has no dependency on this folder.

## How to run a future comparison

1. From the project root, with the original MSD Task01 scans under `_datasets/`, run `python3 _nnunet_benchmark/prepare_colab_bundle.py`. This creates `_nnunet_benchmark/colab_upload/brats_rq1_150cases.zip` locally. The archive contains MRI data and is excluded from Git.
2. For a Colab run, put the bundle in `My Drive/BraTS_nnUNet_Benchmark/` and open the notebook with a GPU runtime. Review the trainer, configuration and checkpoint in step 2 before running the training cells. The proposed starting configuration is `2d` with `nnUNetTrainer_100epochs`.
3. After a completed run, place `nnunet_rq1_results_<config>_<trainer>.json` under `_nnunet_benchmark/results/` and run `python3 _nnunet_benchmark/compare_results.py`.

## How to interpret future scores

Use the **matched grid** for the direct comparison. It retains z = 30 through 124 and resizes each plane to 128 × 128, matching the compact U-Net evaluation. The **native grid** covers 240 × 240 × 155 voxels. Report those scores separately because they cover a different volume and resolution.
