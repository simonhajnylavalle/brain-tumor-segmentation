# Compact U-Net for Brain Tumor Segmentation

Open [the presentation online](https://simonhajnylavalle.github.io/brain-tumor-segmentation/) or open [`docs/index.html`](../../docs/index.html) locally in a WebGL-capable browser. This single HTML file includes both covers, the index, 33 topics, all images and the interactive viewers. No network connection or Python environment is needed to present.

| Key | Action |
| --- | --- |
| ← / → | Step through slides and code highlights |
| M | Jump to the index |
| O | Toggle the overview |
| S | Open speaker view |

## Edit and render

[index.qmd](index.qmd) holds the two covers and the include order. Edit [chapters/](chapters/) for the index and five chapters, [theme.css](theme.css) for styling and [navigation/progress.html](navigation/progress.html) for the index shortcut and progress bars. [labs/labs.html](labs/labs.html) drives the interactive examples. [labs/viewer3d.html](labs/viewer3d.html) supplies both 3D views.

Keep the source folder in its project location. The slides link directly to [../../_figures/](../../_figures/README.md). Run these commands from this folder to render from the existing assets and check the result.

```sh
quarto render
python3 scripts/verify_assets.py
```

Quarto writes a local preview to `rendered/index.html`. The checker uses that preview when present and otherwise checks the published copy in `docs/index.html`. To publish a reviewed update, copy the preview to `../../docs/index.html` and keep `../../docs/.nojekyll` in place.

The reference build uses Quarto 1.9.37. Rendering uses the saved images and embedded data. To recalculate the figures or check the test results against the original checkpoints, follow the [figure guide](../../_figures/README.md).
