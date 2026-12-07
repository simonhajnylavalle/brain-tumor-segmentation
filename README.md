# Whole-tumor segmentation with a 2D U-Net

> **Interactive presentation (GitHub Pages):** [Open the full interactive deck](https://simonhajnylavalle.github.io/brain-tumor-segmentation/) — includes interactive convolution, U-Net, and 32-op parameter ledger inspectors plus a WebGL 3D BraTS tumor viewer (press `M` for the slide index).

The network outlines a brain tumor on axial MRI. It learns from shuffled 2D **slices**. Evaluation puts the predictions back in slice order and scores each **patient**.

## Read one run in execution order

Start at the top of [train.py](train.py). The run settings define the experiment. Below them, `main()` alternates training and validation, then tests the selected model.

### 1. Prepare the patients

- **Patient IDs** come from `get_patient_splits()`. Keeping every slice from a patient in one split prevents leakage between training and testing. [dataset.py](dataset.py) · [Saved split](splits_150_seed42.json)
- **Scan storage.** On a cache miss, `load_patient_nifti()` reads the raw NIfTI image and label pair and calls `preprocess_patient()` in [dataset.py](dataset.py). `prepare_cache()` and `PatientSliceReader` in [cache.py](cache.py) save all four preprocessed MRI channels as `.npy` files once and memory-map them across epochs and experiments.

### 2. Turn one scan into training examples

Both `preprocess_patient()` and the slice dataset live in [dataset.py](dataset.py).

| Operation | What happens with the defaults |
| --- | --- |
| Normalize | For each modality, compute mean and standard deviation over positive voxels of the patient's full scan. Standardize those voxels with `(x − mean) / (std + 1e−8)`. Set the rest to zero. |
| Axial slice extraction | In `preprocess_patient()`, `image[:, :, first_z:stop_z, :]` selects the range along the third axis (z). The default `30:125` keeps 95 planes, z = 30 through 124. The next line selects the same planes from the labels. [See the extraction](dataset.py#L48) |
| Rearrange and resize | On the same line, `.transpose(2, 3, 0, 1)` puts slices first and MRI channels second. Resize MRI with bilinear interpolation and labels with nearest-neighbor to preserve tissue IDs. The image stack is now `(95, 4, 128, 128)`. |
| Retrieve one training slice | In `__getitem__`, `images[slice_index, self.modality_indices]` picks one retained plane and its channels. Index 0 within a patient's stack corresponds to source z = 30. With FLAIR + T1gd, this returns an image `(2, 128, 128)` and a whole-tumor mask `(1, 128, 128)` from `labels[slice_index] > 0`. [See the lookup](dataset.py#L150) |
| Augment | During training, flip the image and mask together. Random intensity changes apply only to nonzero MRI pixels. |

### 3. Follow one batch through the training loop

| Line in `train_one_epoch()` | Where it goes and what comes back |
| --- | --- |
| `for images, masks in batches` | The data loader calls `__getitem__` and stacks the image–mask pairs. [dataset.py](dataset.py) |
| `logits = model(images.to(device))` | Calls `UNet.forward()`. The encoder uses convolution, batch normalization, ReLU, and pooling. The decoder upsamples and joins features from matching encoder layers via skip connections. A 1 × 1 convolution returns one raw score (logit) per pixel. [unet.py](unet.py) |
| `loss = criterion(logits, masks.to(device))` | The chosen loss returns one number. Binary cross-entropy (BCE) measures pixelwise error. Soft Dice measures foreground overlap across the batch. [losses.py](losses.py) |
| `loss.backward()` then `optimizer.step()` | Back in the training loop, PyTorch computes gradients and AdamW updates the weights. [train.py](train.py) |

### 4. Score and inspect the model

`evaluate_patients()` passes each patient's full retained slice stack through the model, computes patient-level loss, applies sigmoid and a threshold, and measures 3D overlap (Dice) per patient. After each epoch, `train.py` keeps the checkpoint with the highest mean validation Dice, then tests that checkpoint once. [evaluation.py](evaluation.py)

`save_training_curves()` turns the epoch history into a figure. The same module provides `explore`, `predict`, and `compare` commands for inspecting scans and predictions. [visualize.py](visualize.py)

## Which parameters are chosen manually?

Edit the settings at the top of [train.py](train.py). For RQ1, change only `MODALITIES` (use `("flair",)` for FLAIR alone). For RQ2, keep both channels and change `LOSS`.

| Choice | Starting values |
| --- | --- |
| Inputs and loss | `MODALITIES = ("flair", "t1gd")`, `LOSS = "bce_dice"`. Loss options are `"bce"`, `"dice"`, and `"bce_dice"`. |
| Patients | `TRAIN_COUNT = 100`, `VAL_COUNT = 25`, `TEST_COUNT = 25`, `SEED = 42`. The counts add up to 150 patients. |
| Preprocessing | `SLICE_RANGE = (30, 125)`, `IMAGE_SIZE = 128`, `AUGMENT = True`, `USE_CACHE = True` |
| Model and prediction | `FEATURES = (16, 32, 64, 128)`, `DROPOUT = 0.1` at the bottleneck, `THRESHOLD = 0.5` |
| Training | `EPOCHS = 15`, `BATCH_SIZE = 32`, `LEARNING_RATE = 0.001`, `WEIGHT_DECAY = 1e-4` |

**Fixed in code.** Training uses AdamW and a cosine learning-rate schedule. The combined loss weights BCE and Soft Dice equally. Horizontal flip, vertical flip, and intensity jitter each have an independent 50% chance. Jitter scales each channel by 0.9–1.1 and adds an offset from −0.1 to 0.1.

**Computed or learned.** Each scan supplies its normalization statistics. Training learns the U-Net weights. The small-tumor cutoff is the median annotated tumor voxel count in the evaluated split.

## Run the experiment

Set `DATA_ROOT` in `train.py` to the local MSD dataset folder, then run from the project directory.

```bash
python3 -m pip install torch numpy nibabel tqdm matplotlib
python3 train.py
```

The default output folder is `runs/<modalities>__<loss>/`. Set `RUN_NAME` to keep a second run of the same condition. Each folder contains the settings used (`config.json`), `history.json`, `curves.png`, `best_model.pt`, and `test_metrics.json`. The metrics include Dice, IoU, precision, recall, and recall within each expert tissue label.

<details>
<summary>Five reported runs on the same 25 test patients</summary>

RQ1 varies the MRI inputs with BCE + Soft Dice fixed. RQ2 varies the loss with FLAIR + T1gd fixed. Both use the middle row as their shared condition.

| MRI input | Loss | Mean patient Dice | Small-tumor Dice |
| --- | --- | ---: | ---: |
| T1gd | BCE + Soft Dice | 0.6459 | 0.5567 |
| FLAIR | BCE + Soft Dice | 0.8048 | 0.7856 |
| FLAIR + T1gd | BCE + Soft Dice | 0.8330 | 0.7883 |
| FLAIR + T1gd | BCE | 0.8171 | 0.7677 |
| FLAIR + T1gd | Soft Dice | 0.8392 | 0.7969 |

</details>
