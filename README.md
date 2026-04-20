# StarDist Object Segmentation for Digital Pathology

A complete pipeline for **nuclei instance segmentation** in histopathology and fluorescence microscopy images using [StarDist](https://github.com/stardist/stardist) — a deep learning method based on star-convex polygon detection.

---

## Project Structure

```
├── introduction_StarDist.ipynb          # Introduction & pretrained model demos
├── Stardist_TRAIN.ipynb                 # Custom model training pipeline
├── Stardist_PREDICT.ipynb               # Inference on 256×256 & large images
├── Segmenting_WSI_using_StarDist.ipynb  # Whole slide image (WSI) segmentation
├── nuclei_fluorescence_sample.jpg       # Sample fluorescence input image
├── h-and-e.jpg                          # Sample H&E stained input image
└── models/
    └── stardist_Saved/                  # Trained model checkpoint
        ├── config.json
        ├── thresholds.json
        ├── weights_best.h5
        ├── weights_last.h5
        └── logs/                        # TensorBoard training logs
```

---

## Notebooks Overview

### 1. `introduction_StarDist.ipynb` — Getting Started
Demonstrates StarDist capabilities with **pretrained models** on different image types.

**Fluorescence Nuclei Segmentation** — Input image vs. prediction overlay using `2D_versatile_fluo`:

![Fluorescence Segmentation](images/intro_fluo_segmentation.png)

**Custom Fluorescence Image** — Segmentation on a custom fluorescence sample:

![Custom Fluorescence Segmentation](images/intro_fluo_custom_segmentation.png)

**Star-Convex Polygon Visualization** — 32-ray polygons with probability scores (left) and label overlay (right):

![Polygon Visualization](images/intro_polygon_visualization.png)

**H&E Stained Image Segmentation** — Input H&E tissue image vs. predicted nuclei labels using `2D_versatile_he`:

![H&E Segmentation](images/intro_he_segmentation.png)

---

### 2. `Stardist_TRAIN.ipynb` — Training
Trains a **custom StarDist2D model** on annotated image–mask pairs.

**Training Data** — Sample input image (left) and corresponding ground truth mask (right):

![Training Data Visualization](images/train_data_visualization.png)

**Predictions vs. Ground Truth** — Model predictions compared to manual labels on validation set:

![Predictions vs GT](images/train_predictions_vs_gt.png)

**Evaluation Metrics** — Precision, Recall, F1, Accuracy, and Panoptic Quality at IoU thresholds 0.1–0.9. Right plot shows TP/FP/FN counts:

![Metrics Plot](images/train_metrics_plot.png)

> At **IoU = 0.5**: Precision = 0.815, Recall = 0.845, F1 = 0.830, Accuracy = 0.709, Panoptic Quality = 0.658

---

### 3. `Stardist_PREDICT.ipynb` — Inference
Applies the custom-trained model to segment new images.

**256×256 Patch Prediction** — Instance segmentation mask overlaid on input:

![256x256 Segmentation](images/predict_256_segmentation.png)

**Polygon + Label Overlay** — Star-convex polygons with detection probabilities (left) and colored instance labels (right):

![Polygon Overlay](images/predict_polygon_overlay.png)

**Large Image Segmentation** — StarDist handles tiling automatically for images larger than training patch size:

![Large Image Prediction](images/predict_large_image.png)

---

### 4. `Segmenting_WSI_using_StarDist.ipynb` — Whole Slide Images
Segments nuclei in **large whole slide images (WSI)** using block-based processing.

**WSI Input** — Multi-scale overview of a whole slide H&E image at different zoom levels:

![WSI Input Overview](images/wsi_input_overview.png)

**WSI Segmentation Output** — Instance labels across the entire slide, processed with `predict_instances_big()`:

![WSI Segmentation Labels](images/wsi_segmentation_labels.png)

**Label Colormaps** — Different colormap renderings of the segmented nuclei:

![WSI Label Colormaps](images/wsi_label_colormaps.png)

**Nuclei Area Distribution** — Log-scale histogram of detected nuclei areas from morphological analysis:

![Area Histogram](images/wsi_area_histogram.png)

---

## Inputs & Outputs

### Inputs

#### Fluorescence Microscopy Image (`.jpg` / `.tif`)
<p align="center">
  <img src="nuclei_fluorescence_sample.jpg" width="400" alt="Fluorescence Input"/>
</p>

#### H&E Stained Tissue Image (`.jpg`)
<p align="center">
  <img src="h-and-e.jpg" width="400" alt="H&E Input"/>
</p>

#### Training Image + Ground Truth Mask (`.tif`)
<p align="center">
  <img src="images/train_data_visualization.png" width="700" alt="Training Data"/>
</p>

#### Whole Slide Image — Multi-Scale Overview (`.svs`)
<p align="center">
  <img src="images/wsi_input_overview.png" width="700" alt="WSI Input"/>
</p>

---

### Outputs

#### Instance Segmentation Mask — Colored labels overlaid on input
<p align="center">
  <img src="images/predict_256_segmentation.png" width="500" alt="Segmentation Output"/>
</p>

#### Star-Convex Polygons — 32-ray polygons with probabilities (left) and label overlay (right)
<p align="center">
  <img src="images/predict_polygon_overlay.png" width="700" alt="Polygon Output"/>
</p>

#### Predictions vs. Ground Truth — Validation set comparison
<p align="center">
  <img src="images/train_predictions_vs_gt.png" width="700" alt="Predictions vs GT"/>
</p>

#### Evaluation Metrics — Precision, Recall, F1, Panoptic Quality vs. IoU threshold
<p align="center">
  <img src="images/train_metrics_plot.png" width="700" alt="Metrics Output"/>
</p>

#### WSI Segmentation — Full slide nuclei detection with `predict_instances_big()`
<p align="center">
  <img src="images/wsi_segmentation_labels.png" width="700" alt="WSI Segmentation Output"/>
</p>

#### Morphological Analysis — Nuclei area distribution (log-scale)
<p align="center">
  <img src="images/wsi_area_histogram.png" width="500" alt="Area Histogram"/>
</p>

---

## Key Highlights

- **Star-Convex Polygon Detection**: Uses 32 radial rays to represent object shapes, capturing non-circular nuclei more accurately than bounding boxes or circles.
- **U-Net Backbone**: 3-level deep U-Net with 32 base filters, ReLU activations, and a 128-filter post-U-Net convolution layer.
- **Pretrained + Custom Training**: Supports both pretrained models (`2D_versatile_fluo`, `2D_versatile_he`) and training on custom annotated datasets.
- **Whole Slide Image Support**: Handles gigapixel images via `predict_instances_big()` with block processing (block_size=4096, overlap=128).
- **Robust Data Augmentation**: Random flips, rotations, intensity scaling (×0.6–2.0), offset (±0.2), and Gaussian noise injection.
- **Comprehensive Evaluation**: Matching-based metrics at IoU thresholds from 0.1 to 0.9, reporting TP/FP/FN counts and quality scores.

---

## Model Configuration

| Parameter | Value |
|-----------|-------|
| Architecture | U-Net |
| Input channels | 1 (grayscale) |
| Radial rays (n_rays) | 32 |
| Grid subsampling | (2, 2) |
| Patch size | 256 × 256 |
| Epochs | 400 |
| Steps per epoch | 100 |
| Learning rate | 0.0003 |
| Batch size | 4 |
| Distance loss | MAE |
| Loss weights | [1, 0.2] |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=40) |
| Background reg. | 0.0001 |

---

## Getting Started

### Requirements
```
stardist
csbdeep
tensorflow
numpy
matplotlib
tifffile
scikit-image
pandas
seaborn
tqdm
```

### Quick Start
```python
from stardist.models import StarDist2D
from csbdeep.utils import normalize
from tifffile import imread

# Load the custom-trained model
model = StarDist2D(None, name='stardist_Saved', basedir='models')

# Read and normalize an image
img = imread('your_image.tif')
img_norm = normalize(img, 1, 99.8, axis=(0, 1))

# Predict instances
labels, details = model.predict_instances(img_norm)
```

---

## References

- **StarDist**: [GitHub](https://github.com/stardist/stardist) | [Paper](https://arxiv.org/abs/1806.03535)
- **Tutorial**: [YouTube — DigitalSreeni](https://youtu.be/3yk9sBja7YI)
- **WSI Tutorial**: [YouTube](https://youtu.be/nCMDZEScF-4)
