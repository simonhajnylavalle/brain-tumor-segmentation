# Whole-tumor segmentation with a compact 2D U-Net

[Interactive presentation](https://simonhajnylavalle.github.io/brain-tumor-segmentation/) · [Quarto source](_XPRÄSENTATION/unet-playground/README.md) · [Figure sources](_figures/README.md) · [Experiment records](_runs/)

The U-Net learns to outline a tumor on individual axial MRI slices. For evaluation, we put the slices back in order and measure how closely the predicted volume overlaps the expert annotation. Each patient contributes one Dice score. A score of 1 means perfect overlap.

**Start with [`train.py`](train.py#L67)** to follow one batch. [`dataset.py`](dataset.py#L144) supplies the MRI and mask, [`unet.py`](unet.py#L81) predicts a score for each pixel, and [`losses.py`](losses.py#L52) compares those scores with the mask. Control returns to `train.py` to update the weights.

## Five completed experiments

All five runs used the same compact 2D U-Net and [patient split](splits_150_seed42.json) of 100 training, 25 validation and 25 test patients. The best mean validation Dice determined the checkpoint for each run. The table links to the held-out scores.

| MRI input | Training loss | Mean 3D Dice | Small-tumor Dice | Test scores |
| --- | --- | ---: | ---: | --- |
| T1gd | BCE + Soft Dice | 0.6459 | 0.5567 | [25 patients](_runs/t1gd_bce_dice/test_metrics.json) |
| FLAIR | BCE + Soft Dice | 0.8048 | 0.7856 | [25 patients](_runs/flair_bce_dice/test_metrics.json) |
| FLAIR + T1gd | BCE + Soft Dice | 0.8330 | 0.7883 | [25 patients](_runs/flair_t1gd_bce_dice/test_metrics.json) |
| FLAIR + T1gd | BCE | 0.8171 | 0.7677 | [25 patients](_runs/flair_t1gd_bce/test_metrics.json) |
| FLAIR + T1gd | Soft Dice | **0.8392** | **0.7969** | [25 patients](_runs/flair_t1gd_dice/test_metrics.json) |

**RQ1 — Which MRI inputs help?** With binary cross-entropy (BCE) plus Soft Dice fixed, combining FLAIR and contrast-enhanced T1 (T1gd) improved mean Dice by 2.82 percentage points over FLAIR alone.

**RQ2 — Which loss helps?** With both inputs fixed, Soft Dice scored 2.21 points above BCE and 0.62 points above the combined loss on this test split. The combined loss led on validation. One split and one seed provide limited evidence for ranking the two Dice-based losses.

Each [run folder](_runs/) contains `config.json`, `history.json` and `test_metrics.json`. The small-tumor group includes cases at or below the test median of 19,109 annotated voxels on the model grid. Raw scans, preprocessing caches and trained weights stay local.

## Follow one patient through the code

Start in [train.py](train.py#L85). The settings at the top define one experiment. In [the epoch loop](train.py#L178), `main()` calls [`train_one_epoch()`](train.py#L67) and then [`evaluate_patients()`](evaluation.py#L73). The steps below trace how an MRI becomes a training example and how the model is scored.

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
| `for images, masks in batches` | The data loader calls `__getitem__` and stacks the image–mask pairs. [dataset.py](dataset.py#L144) |
| `logits = model(images.to(device))` | Calls `UNet.forward()`. The encoder uses convolution, batch normalization, ReLU, and pooling. The decoder upsamples and joins features from matching encoder layers via skip connections. A 1 × 1 convolution returns one raw score (logit) per pixel. [unet.py](unet.py#L81) |
| `loss = criterion(logits, masks.to(device))` | The chosen loss returns one number. Binary cross-entropy (BCE) measures pixelwise error. Soft Dice measures foreground overlap across the batch. [losses.py](losses.py#L52) |
| `loss.backward()` then `optimizer.step()` | Back in the training loop, PyTorch computes gradients and AdamW updates the weights. [train.py](train.py#L76) |

### 4. Score and inspect the model

`evaluate_patients()` passes each patient's full retained slice stack through the model, computes patient-level loss, applies sigmoid and a threshold, and measures 3D overlap (Dice) per patient. After each epoch, the validation score returns to `train.py`, which saves the weights if mean Dice improves. [After training](train.py#L222), it reloads the best weights and evaluates the held-out test patients once. [evaluation.py](evaluation.py)

`save_training_curves()` turns the epoch history into a figure. The same module provides `explore`, `predict`, and `compare` for inspecting scans and predictions. The optional `gallery` command writes diagnostic plots to `_exports/gallery/`. [visualize.py](visualize.py)

## Which parameters are chosen manually?

Edit the settings at the top of [train.py](train.py). For RQ1, change only `MODALITIES` (use `("flair",)` for FLAIR alone). For RQ2, keep both channels and change `LOSS`.

| Choice | Starting values |
| --- | --- |
| Inputs and loss | `MODALITIES = ("flair", "t1gd")`, `LOSS = "bce_dice"`. Loss options are `"bce"`, `"dice"`, and `"bce_dice"`. |
| Patients | `TRAIN_COUNT = 100`, `VAL_COUNT = 25`, `TEST_COUNT = 25`, `SEED = 42`. The counts add up to 150 patients. |
| Preprocessing | `SLICE_RANGE = (30, 125)`, `IMAGE_SIZE = 128`, `AUGMENT = True`, `USE_CACHE = True` |
| Model and prediction | `FEATURES = (16, 32, 64, 128)`, `DROPOUT = 0.1` at the bottleneck, `THRESHOLD = 0.5` |
| Training | `EPOCHS = 15`, `BATCH_SIZE = 32`, `LEARNING_RATE = 0.001`, `WEIGHT_DECAY = 1e-4` |

**Fixed in code.** Training uses AdamW and a cosine learning-rate schedule. The combined loss adds BCE and Soft Dice with weight 1 each. Horizontal flip, vertical flip, and intensity jitter each have an independent 50% chance. Jitter scales each channel by 0.9–1.1 and adds an offset from −0.1 to 0.1.

**Computed or learned.** Each scan supplies its normalization statistics. Training learns the U-Net weights. The small-tumor cutoff is the median annotated tumor voxel count in the evaluated split.

## Run the experiment

The default `DATA_ROOT = "_datasets"` expects `imagesTr/`, `labelsTr/` and `dataset.json` in that folder. Supply the original MSD Task01 data locally. To train a new model, run from the project directory.

```bash
python3 -m pip install torch numpy nibabel tqdm matplotlib
python3 train.py
```

New runs default to `_runs/<modalities>__<loss>/` with two underscores before the loss. The five original folders use one, for example `_runs/flair_t1gd_bce_dice/`. Set a unique `RUN_NAME` to keep a second run of the same condition. Each new local run saves the settings used (`config.json`), `history.json`, `curves.png`, `best_model.pt`, and `test_metrics.json`. The metrics include Dice, IoU, precision, recall, and recall within each expert tissue label.

## Presentation and future work

- **Presentation.** Open the [live slides](https://simonhajnylavalle.github.io/brain-tumor-segmentation/) or open [`docs/index.html`](docs/index.html) locally in a browser. Press **M** for the index. The [figure guide](_figures/README.md) traces the 38 images to their inputs, code and checkpoints.
- **Planned nnU-Net comparison.** The [separate extension](_nnunet_benchmark/README.md) contains data preparation, a Colab notebook and comparison code for RQ1. **The nnU-Net benchmark has not been run.** All reported scores come from the compact 2D U-Net.
