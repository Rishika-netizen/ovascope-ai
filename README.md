# OvaScope — Ovarian Ultrasound Lesion Segmentation AI

An end-to-end medical image segmentation pipeline that isolates ovarian lesions from 2D ultrasound scans and optimizes CPU inference using **ONNX Runtime**. Built on the **MMOTU (`OTU_2d`)** dataset with progressive architecture tuning, qualitative failure analysis, and an interactive **Streamlit** demo.

---

## Key Results

### Segmentation Performance (MMOTU `OTU_2d`, 70 / 15 / 15 Split)

| Version | Architecture & Encoder | Resolution | Training Strategy | Best Val Dice |
| :--- | :--- | :---: | :--- | :---: |
| **v1 (Baseline)** | U-Net (`resnet34`) | `256×256` | BCE + Dice, Flip + Shift/Scale/Rotate, 10 epochs | `0.7657` |
| **v2 (Tuned)** | U-Net (`resnet34`) | `256×256` | + Brightness/Contrast/GaussNoise, Cosine LR, 20 epochs | `0.7917` |
| **v3 (Final)** | **U-Net++ (`efficientnet-b3`)** | **`384×384`** | **Focal + Dice, Cosine LR, 2× Flip TTA, 25 epochs** | **`0.8355`** |

*Overall improvement: **`+0.0698` Val Dice** over the baseline.*

### CPU Inference Latency Benchmark (ONNX Runtime vs. PyTorch)

| Model | Resolution | PyTorch CPU | ONNX Runtime CPU | Speedup | Latency Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **v2** (`U-Net / ResNet-34`) | `256×256` | `357.79 ms` | **`192.95 ms`** | **1.85×** | **46.1%** |
| **v3** (`U-Net++ / EfficientNet-B3`) | `384×384` | `867.88 ms` | **`520.59 ms`** | **1.67×** | **40.0%** |

*Accuracy vs. Latency Trade-off:* **v2** is nearly **2.7× faster** on CPU (`192.95 ms/image`), making it ideal for resource-constrained environments, while **v3** delivers **`+0.0438` higher Dice** (`0.8355`) for higher-precision screening.

---

## Visual Results & Failure Analysis

### Sample Predictions vs. Ground Truth
![Baseline Predictions](assets/baseline_predictions.png)

### Failure Analysis (Lowest-Dice Test Scans)
![Failure Analysis](assets/failure_analysis.png)

Common failure modes observed on low-scoring test scans:
* **Low-contrast boundaries:** Healthy or solid lesions blending directly into surrounding background tissue.
* **Acoustic shadowing & speckle noise:** Ultrasound artifacts obscuring parts of the cyst wall.
* **Small/irregular lesions:** Higher sensitivity to pixel-level boundary shifts at lower Dice denominators.

---

## Pipeline Overview

1. **Preprocessing (`src/dataset.py`)**
   * Applies **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to enhance low-contrast ultrasound boundaries against speckle noise.
   * Uses `cv2.INTER_NEAREST` resizing for masks to preserve crisp binary labels.
   * Converts grayscale scans into 3-channel normalized tensors for ImageNet-pretrained encoders.
2. **Modeling & Training (`src/train_seg.py`)**
   * Built with `segmentation-models-pytorch` and PyTorch (`AdamW` + `CosineAnnealingLR`).
   * Combines **Focal/BCE + Dice Loss** to balance pixel-level classification with foreground-background class imbalance.
   * Evaluates **v3** using **2× Test-Time Augmentation (TTA)** (original + horizontal flip probability averaging).
3. **Optimization & Serving (`src/export_onnx.py`, `app.py`)**
   * Exports trained checkpoints to **ONNX** (opset 17) with dynamic batch axes and benchmarks PyTorch vs. ONNX Runtime CPU execution.
   * Wraps `ovascope_unetpp_v3.onnx` in a **Streamlit** UI displaying the CLAHE-enhanced scan, red lesion overlay, estimated lesion area (%), and real-time latency (ms).

---

## Dataset

* **MMOTU (`OTU_2d`)**: Multi-Modality Ovarian Tumor Ultrasound dataset containing **1,469 2D ultrasound images** paired with pixel-wise lesion segmentation masks.
* Original repository: [MMOTU_DS2Net](https://github.com/cv516Buaa/MMOTU_DS2Net)

---

## Repository Structure

```text
ovascope-ai/
├── assets/
│   ├── baseline_predictions.png
│   └── failure_analysis.png
├── notebooks/
│   └── ovascope_training.ipynb
├── src/
│   ├── dataset.py
│   ├── train_seg.py
│   └── export_onnx.py
├── app.py
├── ovascope_unetpp_v3.onnx
├── requirements.txt
└── README.md
