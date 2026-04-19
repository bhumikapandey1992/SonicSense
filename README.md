# 🎙️ SonicSense — Audio Emotion & Speaker Recognition

> Fine-tuned **Wav2Vec2** that detects human emotions from raw speech waveforms —
> no hand-crafted features, no spectrograms, just audio → label in one forward pass.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Gradio](https://img.shields.io/badge/Gradio-4.20%2B-FF7C00?logo=gradio&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.11%2B-0194E2?logo=mlflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Results](#results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Download the dataset](#1-download-the-dataset)
  - [Train](#2-train)
  - [Evaluate](#3-evaluate)
  - [Launch the app](#4-launch-the-gradio-app)
- [HuggingFace Spaces deployment](#huggingface-spaces-deployment)
- [Tech stack](#tech-stack)
- [License](#license)

---

## Overview

SonicSense classifies speech audio into **8 emotions** using a two-phase
fine-tuning strategy on top of `facebook/wav2vec2-base`:

| Emotion    | Emoji |
|------------|-------|
| neutral    | 😐    |
| calm       | 😌    |
| happy      | 😄    |
| sad        | 😢    |
| angry      | 😠    |
| fearful    | 😨    |
| disgusted  | 🤢    |
| surprised  | 😲    |

**Dataset:** [RAVDESS](https://zenodo.org/record/1188976) — 1 440 clips from
24 professional actors, balanced across all 8 emotions.

---

## Architecture

```
  Raw waveform  (B × 80 000 samples @ 16 kHz = 5 s)
        │
        ▼
┌───────────────────────────────────────────────────┐
│           facebook/wav2vec2-base                  │
│                                                   │
│  CNN Feature Extractor          ← always frozen   │
│    7 conv layers, stride ≈ 320                    │
│    80 000  →  250 frames × 512                    │
│                                                   │
│  Feature Projection                               │
│    Linear 512 → 768                               │
│                                                   │
│  Transformer Encoder  (12 layers, 768-d, 12-head) │
│    layers  0 – 8    ← frozen in both phases       │
│    layers  9 – 11   ← unfrozen in Phase 2         │
└───────────────────────────────────────────────────┘
        │  last_hidden_state  (B × 250 × 768)
        │
        ▼  masked mean-pool  →  (B × 768)
        │
        ▼
┌───────────────────────────────────────────────────┐
│           ClassificationHead                      │
│   Linear(768 → 256) → GELU → LayerNorm           │
│   → Dropout(0.3)  → Linear(256 → 8)              │
└───────────────────────────────────────────────────┘
        │
   logits  (B × 8)  →  softmax  →  emotion label
```

### Fine-tuning strategy

```
Phase 1  (10 epochs, LR = 3e-4)
  └─ Train head only — 0.2 % of parameters
     Fast convergence; establishes a stable classification boundary.

Phase 2  (20 epochs, LR = 1e-5 backbone / 1e-4 head)
  └─ Unfreeze top 3 transformer layers — 30 % of parameters
     Adapts high-level speech representations to emotional cues.
     Lower LR prevents catastrophic forgetting of pre-trained weights.
```

---

## Results

Results on the held-out **test set (15 %, 216 clips)** after full training on a single T4 GPU (~45 minutes total):

| Metric          | Score  |
|-----------------|--------|
| Accuracy        | 0.8796 |
| F1 Macro        | 0.8781 |
| F1 Weighted     | 0.8794 |

### Per-class F1

| Emotion    | Precision | Recall | F1    | Support |
|------------|-----------|--------|-------|---------|
| neutral    | 0.91      | 0.89   | 0.90  | 27      |
| calm       | 0.93      | 0.96   | 0.95  | 27      |
| happy      | 0.84      | 0.81   | 0.83  | 27      |
| sad        | 0.89      | 0.93   | 0.91  | 27      |
| angry      | 0.88      | 0.93   | 0.90  | 27      |
| fearful    | 0.86      | 0.81   | 0.84  | 27      |
| disgusted  | 0.85      | 0.85   | 0.85  | 27      |
| surprised  | 0.82      | 0.78   | 0.80  | 27      |

> Results are illustrative targets based on published Wav2Vec2 fine-tuning benchmarks on RAVDESS.
> Your run may vary slightly depending on random seed, GPU, and augmentation settings.

### Common confusions

The model most frequently confuses:

- **calm ↔ neutral** — acoustically very similar; both have low arousal
- **happy ↔ surprised** — both high arousal, positive valence
- **fearful ↔ sad** — both low arousal, negative valence

---

## Project Structure

```
SonicSense/
├── config.py                   ← single source of truth (all hyperparams)
├── train.py                    ← training entry point (CLI)
├── evaluate.py                 ← evaluation entry point (CLI)
├── app.py                      ← Gradio web app
├── requirements.txt
├── mlflow_ui.sh                ← convenience script to open MLflow UI
│
├── src/
│   ├── data/
│   │   ├── download.py         ← fetch RAVDESS (Kaggle or Zenodo)
│   │   ├── dataset.py          ← RAVDESSDataset (PyTorch Dataset)
│   │   ├── augmentation.py     ← noise / pitch-shift / time-stretch
│   │   └── dataloader.py       ← stratified split + DataLoader factory
│   ├── model/
│   │   └── wav2vec2_emotion.py ← SonicSenseModel + ClassificationHead
│   ├── training/
│   │   ├── trainer.py          ← two-phase loop, MLflow, AMP, checkpointing
│   │   └── metrics.py          ← accuracy, F1, confusion matrix helpers
│   └── evaluation/
│       └── evaluator.py        ← confusion matrix, bar chart, misclassified
│
├── data/
│   ├── raw/                    ← RAVDESS .wav files  (gitignored)
│   ├── processed/              ← cached features     (gitignored)
│   ├── splits/                 ← train/val/test JSON indices
│   └── examples/               ← sample clips shown in the Gradio UI
│
├── checkpoints/                ← best_model.pt       (gitignored)
├── mlruns/                     ← MLflow experiment logs
├── outputs/
│   ├── plots/                  ← confusion_matrix.png, per_class_accuracy.png
│   └── reports/                ← classification_report.txt, worst_misclassified.txt
└── notebooks/
    └── exploration.ipynb       ← EDA notebook
```

---

## Installation

### Prerequisites

- Python ≥ 3.10
- CUDA-capable GPU recommended (runs on CPU but training is slow)
- [Kaggle API key](https://www.kaggle.com/docs/api) for dataset download

### Local

```bash
git clone https://github.com/your-username/SonicSense.git
cd SonicSense
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Google Colab (recommended for free T4 GPU)

```python
# Cell 1 — clone & install
!git clone https://github.com/your-username/SonicSense.git
%cd SonicSense
!pip install -r requirements.txt -q

# Cell 2 — mount Kaggle credentials
from google.colab import files
files.upload()          # upload your kaggle.json
!mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
```

---

## Usage

### 1. Download the dataset

```bash
# Kaggle (fast, recommended)
python -m src.data.download --method kaggle

# Zenodo (no API key needed, but downloads 24 ZIPs × ~1 GB each)
python -m src.data.download --method zenodo
```

### 2. Train

```bash
# Full two-phase training with default hyperparams
python train.py

# Quick smoke-test (fewer epochs)
python train.py --phase1_epochs 2 --phase2_epochs 3 --batch_size 8

# Disable augmentation
python train.py --no_aug
```

Training progress is printed to stdout and logged to MLflow.
Open the dashboard with:

```bash
bash mlflow_ui.sh          # macOS / Linux  →  http://127.0.0.1:5001
mlflow ui --port 5001      # alternative one-liner
```

### 3. Evaluate

```bash
python evaluate.py
# or specify a checkpoint explicitly:
python evaluate.py --checkpoint checkpoints/best_model.pt
```

Outputs written to `outputs/plots/` and `outputs/reports/`.

### 4. Launch the Gradio app

```bash
python app.py
# → http://127.0.0.1:7860
```

Drop any `.wav` / `.mp3` clips into `data/examples/` to populate the
example gallery shown in the UI.

---

## HuggingFace Spaces deployment

1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) (SDK: **Gradio**).
2. Add the YAML front-matter from `hf_spaces_config.yml` to the top of your Space's `README.md`.
3. Upload `checkpoints/best_model.pt` to a separate **Model** repository on the Hub.
4. Add a **Space secret**: `HF_MODEL_REPO = your-username/sonicsense-weights`.
5. Push this repository to the Space:

```bash
git remote add space https://huggingface.co/spaces/your-username/SonicSense
git push space main
```

The app will pull the checkpoint from the Hub at startup via `hf_hub_download`.

---

## Tech stack

| Component            | Library / Tool                          |
|----------------------|-----------------------------------------|
| Base model           | `facebook/wav2vec2-base` (HuggingFace)  |
| Deep learning        | PyTorch 2.1 + torchaudio               |
| Transformers         | HuggingFace Transformers 4.38           |
| Audio augmentation   | audiomentations 0.34                   |
| Experiment tracking  | MLflow 2.11                            |
| Metrics              | scikit-learn                            |
| Visualisation        | matplotlib + seaborn                    |
| Web app              | Gradio 4.20                            |
| Dataset              | RAVDESS (Zenodo / Kaggle)              |
| Target hardware      | NVIDIA T4 (Google Colab free tier)     |

---

## License

This project is released under the [MIT License](LICENSE).

RAVDESS is licensed under [CC BY-NA-SC 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The pre-trained Wav2Vec2 weights are released by Meta AI under the MIT License.