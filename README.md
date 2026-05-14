# HVI-FDNet: Frequency Decoupling Network for Low-Light Image Enhancement

[![Pytorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?e&logo=PyTorch&logoColor=white)](https://pytorch.org/)

This is the official PyTorch implementation of the paper **"HVI-FDNet: Frequency Decoupling Network for Low-Light Image Enhancement"**.

## 📖 Introduction

Low-light image enhancement is severely challenged by severe noise, color distortion, and loss of texture details. To address these issues, we propose **HVI-FDNet**, a novel Frequency Decoupling Network based on the **HVI color space**.

HVI-FDNet employs a **dual-branch collaborative recovery** mechanism:

1. **Intensity Branch**: Recovers global illumination and ensures large-scale luminance continuity.
2. **HV Branch**: Restores color fidelity, preserves structural details, and suppresses noise.

**Core Modules:**

- **HLFAE (High-Low Frequency Adaptive Enhancement)**: Decomposes features into low-frequency illumination bases and high-frequency detail residuals, with edge-guided adaptive gating to selectively enhance reliable structures while suppressing noise.
- **MLKA (Multi-scale Large Kernel Attention)**: Captures multi-scale contextual information to effectively reconstruct high-quality images.

Extensive experiments on **9 benchmark datasets** (including _LOLv1, LOLv2, and Sony-Total-Dark_) demonstrate that HVI-FDNet achieves state-of-the-art performance in both quantitative metrics and visual quality.

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/Anan-yu/HVI-FDNet.git
cd HVI-FDNet
```

### 2. Prepare the Environment

We recommend using Anaconda to manage your environment:

```bash
conda create -n hvifdnet python=3.8
conda activate hvifdnet
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## 📁 Repository Structure

```
HVI-FDNet/
├── checkpoints/       # Pre-trained models (Download and place here)
├── data/              # Data configuration and dataset loaders (LOLv1, LOLv2, etc.)
├── loss/              # Loss functions (L1, SSIM, Edge, Perceptual/LPIPS)
├── net/               # Network architectures (FDNet, HLFAE, LCA, etc.)
├── train.py           # Training script
├── eval.py            # Evaluation/Testing script
├── requirements.txt   # Project dependencies
└── README.md
```

_(Note: We adapt `loss/` and `net/` based on the actual repository structure in this codebase.)_

---

## 📦 Datasets

Please download the conventional low-light enhancement datasets (e.g., [LOLv1](https://daooshee.github.io/BMVC2018website/), [LOLv2](https://github.com/flyywh/CVPR-2020-Semi-Low-Light), Sony-Total-Dark) and organize them in the `./data/` directory or modify the dataset paths in the corresponding configuration files.

---

## 💻 Usage

### Quick Start / Evaluation

To test the pre-trained model on your datasets, simply run `eval.py`

```bash
# Example evaluation command
python eval.py --dataset lolv1 --checkpoint ./checkpoints/best_model.pth
```

_(Please adjust the arguments according to `eval.py`'s argparse configurations)._

### Training

The training process is supervised by a composite loss function: **$L = L_1 + L_{SSIM} + L_{Edge} + L_{Perceptual (LPIPS)}$**.
The model is optimized using the **Adam** optimizer with **Cosine Annealing** learning rate decay.

```bash
# Example training command
python train.py --dataset lolv1
```

---


