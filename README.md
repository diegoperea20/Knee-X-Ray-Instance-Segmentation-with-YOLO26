# Knee X-Ray Instance Segmentation with YOLO26

![Python](https://img.shields.io/badge/python-3.11%2B-blue)

![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.x-green)
![GPU](https://img.shields.io/badge/CUDA-required-76B900)

Instance segmentation of anatomical structures in lateral knee X-ray images using a **YOLO26m-seg** model trained with the [Ultralytics](https://docs.ultralytics.com/) framework. The trained model detects and segments five structures of interest: three femoral condyles, the patella, and the tibia.

<p align="center">
  <img src="output.png" alt="Segmentation results: original image vs. ground truth vs. model prediction">
</p>

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [License](#license)
- [Author](#author)

---

## Overview

This project implements the complete lifecycle of a medical imaging segmentation system:

1. **Data acquisition** — Downloading the annotated dataset from Roboflow.
2. **Training** — Fine-tuning a pre-trained YOLO26m-seg model with transfer learning (backbone partially frozen).
3. **Evaluation** — Quantitative assessment on a held-out test set (mAP, precision, recall for both bounding boxes and masks).
4. **Qualitative analysis** — Side-by-side visual comparison of the original X-ray, the ground-truth annotations, and the model predictions, including per-class IoU scores.

## Dataset

The dataset is publicly available on Roboflow Universe:

> [Knee Lateral Graphy – v6](https://universe.roboflow.com/electromtech/knee-lateral-graphy)

| Property | Value |
|---|---|
| Task | Instance segmentation (polygon annotations, YOLO format) |
| Splits | 1,566 train / 57 validation / 54 test images |
| Classes | 5 |

**Class definitions:**

| ID | Class | Description | Color (visualizations) |
|---|---|---|---|
| 0 | `condyle1` | Femoral condyle (region 1) | Red |
| 1 | `condyle2` | Femoral condyle (region 2) | Orange |
| 2 | `condyle3` | Femoral condyle (region 3) | Green |
| 3 | `patella` | Patella | Cyan |
| 4 | `tibia` | Tibia | Magenta |

## Results

Final evaluation of `knee_seg_best.pt` on the **test set** (`imgsz=640`):

### Global metrics

| Metric | Boxes | Masks |
|---|---|---|
| Precision | 0.932 | 0.781 |
| Recall | 0.873 | 0.775 |
| mAP@50 | 0.968 | 0.774 |
| mAP@50-95 | 0.709 | 0.582 |

### Per-class metrics (masks)

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| condyle1 | 0.690 | 0.759 | 0.709 | 0.389 |
| condyle2 | 0.418 | 0.400 | 0.243 | 0.063 |
| condyle3 | 0.870 | 0.907 | 0.952 | 0.752 |
| patella | 0.949 | 0.808 | 0.971 | 0.951 |
| tibia | 0.974 | 1.000 | 0.995 | 0.754 |

**Model details:** YOLO26m-seg · 23.5M parameters (fused) · 121.4 GFLOPs · 100 epochs · batch 16 · input size 640 · AdamW optimizer · trained on an NVIDIA Tesla T4.

## Installation

### Requirements

- Python **3.11+**
- NVIDIA GPU with CUDA support (recommended for training; CPU works for inference)
- [uv](https://docs.astral.sh/uv/) package manager

### Setup with uv (recommended)

```bash
# Clone the repository
git clone <repo>
cd <repo-name>

# Create the virtual environment and install all dependencies
uv sync
```
Since create 0 the uv 
Create the project with uv without initializing git use --bare

```python
uv init --python 3.11 --bare
```

But create the file .python-version

Option A: Using requirements.txt

```python
# Generate requirements.txt from pyproject.toml
uv pip compile pyproject.toml -o requirements.txt

#if use pip :
pip install -r requirements.txt 

# Install dependencies from requirements.txt

uv add -r requirements.txt
```

Option B: Direct sync

```python
uv sync
```

### Setup with pip (alternative)

```bash
# Generate a pinned requirements.txt from pyproject.toml
uv pip compile pyproject.toml -o requirements.txt

pip install -r requirements.txt
```

> **Note:** PyTorch is installed from the official CUDA 13.0 index (`pytorch-cu130`), as configured in `pyproject.toml`. Adjust the index URL if your setup requires a different CUDA version.

## Usage

### Notebook workflow

Open and run [`medical.ipynb`](medical.ipynb), which contains the full pipeline:

1. GPU environment check
2. Dataset download from Roboflow
3. Model training (with automatic checkpoint resume)
4. Test-set evaluation with global and per-class metrics
5. Qualitative results: side-by-side panels (**original | ground truth | prediction**) with per-class IoU percentages and a fixed color palette per class

### Inference with the trained model

```python
from ultralytics import YOLO

model = YOLO("knee_seg_best.pt")

# Run segmentation on a single image
results = model.predict("path/to/knee_xray.jpg", conf=0.25, imgsz=1024)

# Visualize masks, boxes and confidence scores
results[0].show()
```

## Project Structure

```
medicaldata/
├── medical.ipynb            # Full pipeline: download, training, evaluation, visual analysis
├── knee_seg_best.pt         # Best trained weights (YOLO26m-seg)
├── Knee-Lateral-Graphy-6/   # Dataset: train / valid / test splits + data.yaml
├── runs/                    # Training artifacts: checkpoints, plots, metrics
├── pyproject.toml           # Project metadata and dependencies
├── requirements.txt         # Pinned dependencies for pip workflows
└── uv.lock                  # Lockfile for reproducible environments
```

## License

- **Code:** released under the [MIT License](https://opensource.org/licenses/MIT).
- **Dataset:** distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) via Roboflow Universe (workspace `electromtech`).

### 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author / Autor

**Diego Ivan Perea Montealegre**

- GitHub: [@diegoperea20](https://github.com/diegoperea20)

---

Created by [Diego Ivan Perea Montealegre](https://github.com/diegoperea20)