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
Demonstrates StarDist capabilities with **pretrained models** on different image types:
- Fluorescence nuclei segmentation (`2D_versatile_fluo`)
- Custom fluorescence image segmentation
- H&E stained image segmentation (`2D_versatile_he`)
- Star-convex polygon visualization with probability scores

### 2. `Stardist_TRAIN.ipynb` — Training
Trains a **custom StarDist2D model** on annotated image–mask pairs:
- 85/15 train–validation split
- Data augmentation: random flip/rotation, intensity changes, Gaussian noise
- Threshold optimization on validation set
- Evaluation with matching-based metrics (Precision, Recall, F1, Panoptic Quality) across multiple IoU thresholds

### 3. `Stardist_PREDICT.ipynb` — Inference
Applies the custom-trained model to segment new images:
- Prediction on 256×256 patches
- Prediction on **larger images** with automatic tiling
- Polygon and label overlay visualizations

### 4. `Segmenting_WSI_using_StarDist.ipynb` — Whole Slide Images
Segments nuclei in **large whole slide images (WSI)** using block-based processing:
- Custom normalizer for consistent intensity scaling
- `predict_instances_big()` with configurable tile size and overlap
- Morphological analysis: area, equivalent diameter, mean intensity, solidity
- Statistical visualization of object properties

---

## Inputs & Outputs

### Inputs

| Type | Description | Format |
|------|-------------|--------|
| **Training images** | Raw microscopy image patches | `.tif`, single-channel |
| **Ground truth masks** | Instance segmentation labels (each nucleus = unique integer) | `.tif` |
| **Fluorescence images** | Nuclei fluorescence samples | `.jpg` / `.tif` |
| **H&E images** | Hematoxylin & Eosin stained tissue | `.jpg` |
| **Whole slide images** | Full pathology slides | `.svs` |

### Outputs

| Type | Description |
|------|-------------|
| **Instance segmentation masks** | Integer-labeled images where each detected nucleus has a unique ID |
| **Star-convex polygons** | Polygon coordinates + probability scores per detected object |
| **Trained model** | Saved weights (`weights_best.h5`), config, and optimized thresholds |
| **Morphological metrics** | Per-object area, diameter, intensity, solidity (DataFrame) |
| **Evaluation metrics** | Precision, Recall, F1, Accuracy, Panoptic Quality vs. IoU threshold |
| **Visualizations** | Label overlays, polygon renderings, metric plots, area histograms |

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
