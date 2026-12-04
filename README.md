<div align="center">

# ReDy: Representation Dynamics-Guided Conditional Computation for Efficient Event-based Object Detection

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue.svg)](https://aaai.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## News
- **[2026.12.1]** Our paper **ReDy** has been accepted to **AAAI 2027**!

---

## Overview

Recurrent event-based object detectors aggregate asynchronous event streams into high-rate temporal windows and apply the full perception backbone uniformly at every window. We observe that recurrent representations evolve along **locally predictable cross-window trajectories** for most windows (over 93% of windows on 1Mpx exhibit trajectory residuals below 3%), while directly skipping windows and freezing recurrent states causes severe accuracy degradation.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Overview of ReDy">
</p>

---

## Main Results

### Gen1 and 1Mpx Benchmarks (Table 1)

| Method | Backbone | Params (M) | Gen1 mAP (%) | Gen1 FLOPs (G) | Gen1 Latency (ms) | 1Mpx mAP (%) | 1Mpx FLOPs (G) | 1Mpx Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RVT-B | Transformer + RNN | 18.5 | 47.2 ± 0.1 | 3.5 | 12.5 ± 0.3 | 47.4 ± 0.1 | 10.3 | 14.7 ± 0.4 |
| Lightweight RVT | CNN + RNN | 4.8 | 44.0 ± 0.1 | 1.4 | 7.5 ± 0.1 | 43.6 ± 0.2 | 4.1 | 8.2 ± 0.2 |
| **ReDy<sup>RVT</sup>-20%** | Transformer + RNN | 18.9 | **47.0 ± 0.1** | **2.1 (↓40%)** | **8.5 ± 0.1 (↓32%)** | **47.2 ± 0.2** | **6.1 (↓41%)** | **9.6 ± 0.2 (↓35%)** |
| **ReDy<sup>RVT</sup>-33%** | Transformer + RNN | 18.9 | 47.1 ± 0.2 | 2.5 (↓29%) | 9.5 ± 0.1 (↓24%) | 47.3 ± 0.2 | 7.5 (↓27%) | 10.9 ± 0.2 (↓26%) |
| **ReDy<sup>RVT</sup>-50%** | Transformer + RNN | 18.9 | 47.4 ± 0.2 | 3.1 (↓11%) | 10.1 ± 0.1 (↓19%) | 47.6 ± 0.2 | 9.2 (↓11%) | 11.8 ± 0.1 (↓20%) |
| SAST-CB | Transformer + RNN | 18.9 | 48.2 ± 0.2 | 2.4 | 26.8 ± 0.3 | 48.7 ± 0.3 | 6.4 | 28.4 ± 0.2 |
| **ReDy<sup>SAST-CB</sup>-20%** | Transformer + RNN | 19.3 | **48.0 ± 0.3** | **1.9 (↓21%)** | **12.8 ± 0.3 (↓52%)** | **48.4 ± 0.1** | **5.4 (↓16%)** | **14.3 ± 0.2 (↓50%)** |
| SMamba | Mamba + RNN | 16.7 | 50.4 ± 0.2 | 2.4 | 41.7 ± 0.3 | 49.3 ± 0.3 | 7.4 | 45.2 ± 0.4 |
| **ReDy<sup>SMamba</sup>-20%** | Mamba + RNN | 17.1 | **50.2 ± 0.3** | **1.9 (↓21%)** | **18.7 ± 0.2 (↓55%)** | **49.1 ± 0.3** | **5.6 (↓24%)** | **19.3 ± 0.2 (↓57%)** |
| EvRT-DETR-T | Transformer + RNN | 34.4 | 51.6 ± 0.3 | 15.2 | 13.7 ± 0.2 | 49.5 ± 0.3 | 43.2 | 16.8 ± 0.2 |
| **ReDy<sup>EvRT-DETR</sup>-20%** | Transformer + RNN | 37.4 | **51.3 ± 0.2** | **5.1 (↓66%)** | **9.6 ± 0.3 (↓30%)** | **49.3 ± 0.3** | **14.8 (↓66%)** | **12.1 ± 0.2 (↓28%)** |

### eTraM Roadside Traffic Benchmark (Table 2, $\rho = 0.20$)

| Method | mAP (%) | FLOPs (G) | Latency (ms) |
| :--- | :---: | :---: | :---: |
| RVT-B / **ReDy<sup>RVT</sup>** | 29.5 ± 0.2 / **29.4 ± 0.1** | 10.3 / **6.2** | 13.1 ± 0.4 / **9.4 ± 0.2** |
| SAST-CB / **ReDy<sup>SAST</sup>** | 30.0 ± 0.2 / **29.7 ± 0.2** | 6.2 / **5.3** | 28.8 ± 0.3 / **15.6 ± 0.3** |
| SMamba / **ReDy<sup>SMamba</sup>** | 32.6 ± 0.2 / **32.4 ± 0.2** | 6.6 / **5.4** | 32.1 ± 0.2 / **15.7 ± 0.2** |

---

## Repository Structure

```text
ReDy/
├── redy/
│   ├── allocator.py                     # ReDy allocator and baselines
│   ├── distillation.py                  # Two-stage distillation
│   ├── data_utils.py                    # Data and detector helpers
│   └── models/
│       ├── lightweight_block.py         # Lightweight spatial block
│       ├── redy_rvt.py                  # ReDy on RVT
│       ├── redy_sast.py                 # ReDy on SAST-CB
│       ├── redy_smamba.py               # ReDy on SMamba
│       └── redy_evrt_detr.py            # ReDy on EvRT-DETR
├── scripts/
│   ├── train_lightweight_backbone.py    # Distillation training
│   ├── eval_redy.py                     # Calibration and evaluation
│   ├── benchmark_efficiency.py          # Latency and FLOPs benchmark
│   └── analysis/
│       ├── trajectory_predictability.py # Trajectory residual analysis
│       ├── state_freezing_analysis.py   # State-freezing analysis
│       └── proxy_fidelity.py            # Proxy fidelity analysis
├── config/                              # Dataset and model configs
├── models/, data/, modules/, utils/     # Base RVT detector and evaluator
├── train.py, validation.py              # Base RVT training and eval
└── requirements.txt
```

---

## Installation

### 1. Create Environment

```bash
conda create -y -n redy python=3.10 pip
conda activate redy

# Install PyTorch (adjust CUDA version to match your GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Datasets

Follow the standard [RVT](https://github.com/uzh-rpg/RVT) preprocessing pipeline to obtain 50-ms stacked histograms (`nbins=10`, 20 channels) for **Gen1**, **1Mpx (Gen4)**, or **eTraM**:

```text
/path/to/datasets/
├── gen1/
│   ├── train/
│   ├── val/
│   └── test/
└── gen4/          # 1Mpx (spatially downsampled by 2x)
    ├── train/
    ├── val/
    └── test/
```

---

## Quick Start (ReDy<sup>RVT</sup>)

> **Note on Weights:** Pretrained model weights are not hosted in this repository. Please obtain or train the full backbone detector checkpoint first (using `train.py` or the official [RVT](https://github.com/uzh-rpg/RVT) release), then distill the lightweight backbone with the two-stage pipeline below.

### Step 1: Train or Prepare the Full Backbone Detector

To train RVT-B from scratch using the official configuration:

```bash
# 1Mpx (Gen4)
python train.py model=rnndet dataset=gen4 dataset.path=/path/to/gen4 +experiment/gen4="base.yaml"

# Gen1
python train.py model=rnndet dataset=gen1 dataset.path=/path/to/gen1 +experiment/gen1="base.yaml"
```

### Step 2: Two-Stage Lightweight Backbone Distillation

Freeze the full backbone, downsampling layers, ConvLSTMs, PAFPN, and YOLOX head, and train only the four `LightweightBlock` modules (**0.362M** parameters):

- **Phase A (Teacher-Forced State Distillation)**: 5 epochs, AdamW (`lr=1e-3`, `weight_decay=1e-4`), gradient accumulation over 8 sequential windows.
- **Phase B (Detection-Aware Rollout Distillation)**: 20 epochs, Adam (`lr=2e-4`), rollout length $K \in \{3, 4, 5\}$, $\lambda_{\text{state}} = 0.1$, $\lambda_{\text{det}} = 1.0$.

```bash
# Full two-stage distillation on 1Mpx (Gen4)
python scripts/train_lightweight_backbone.py \
    --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
    --dataset-cfg config/dataset/gen4.yaml \
    --data-root /path/to/gen4 \
    --output-dir outputs/redy_rvt_1mpx

# Full two-stage distillation on Gen1
python scripts/train_lightweight_backbone.py \
    --full-checkpoint /path/to/rvt_b_gen1.ckpt \
    --dataset-cfg config/dataset/gen1.yaml \
    --data-root /path/to/gen1 \
    --partition-split-32 1 \
    --output-dir outputs/redy_rvt_gen1
```

<details>
<summary><b>Two-Stage Distillation Ablation Commands</b></summary>

```bash
# Phase A only
python scripts/train_lightweight_backbone.py ... --stage phase_a

# Phase B only (from random initialization)
python scripts/train_lightweight_backbone.py ... --stage phase_b

# Phase B without detection loss (lambda_det = 0)
python scripts/train_lightweight_backbone.py ... --lambda-det 0.0

# Phase B without state distillation loss (lambda_state = 0)
python scripts/train_lightweight_backbone.py ... --lambda-state 0.0
```

</details>

### Step 3: Online Threshold Calibration & Causal Evaluation

First calibrate $(\tau_1, \eta)$ on held-out sequences for target budget $\rho \in \{0.20, 0.33, 0.50\}$ and maximum consecutive lightweight updates $M = 5$ (no evaluation labels used):

```bash
python scripts/eval_redy.py \
    --mode calibrate \
    --allocator redy \
    --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
    --lightweight-checkpoint outputs/redy_rvt_1mpx/phase_b/lightweight_best.pt \
    --dataset-cfg config/dataset/gen4.yaml \
    --data-root /path/to/gen4 \
    --budget 0.20 \
    --max-lightweight-steps 5 \
    --output outputs/calibration/redy_1mpx_rho020_M5.json
```

Then run strict single-pass causal evaluation on the evaluation split:

```bash
python scripts/eval_redy.py \
    --mode evaluate \
    --allocator redy \
    --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
    --lightweight-checkpoint outputs/redy_rvt_1mpx/phase_b/lightweight_best.pt \
    --dataset-cfg config/dataset/gen4.yaml \
    --data-root /path/to/gen4 \
    --eval-split val \
    --budget 0.20 \
    --max-lightweight-steps 5 \
    --calibration outputs/calibration/redy_1mpx_rho020_M5.json \
    --output outputs/eval/redy_1mpx_rho020_M5.json
```

<details>
<summary><b>Baseline Allocators and Ablations</b></summary>

```bash
# Online comparison allocators: periodic, random, event_count, voxel_diff, repr_diff
python scripts/eval_redy.py --mode evaluate --allocator periodic --budget 0.20 ...

# Frozen state update vs. Lightweight state update
python scripts/eval_redy.py --mode evaluate --allocator redy --state-update frozen --budget 0.20 ...

# Maximum consecutive lightweight updates M in {5, 9, inf}
python scripts/eval_redy.py --mode evaluate --allocator redy --max-lightweight-steps inf --budget 0.20 ...
```

</details>

### Step 4: Streaming Latency and Executed FLOPs Benchmark

Discards the first 50 windows as warm-up and measures average batch-one end-to-end streaming latency over the next 500 windows with CUDA synchronization:

```bash
# 1Mpx (Gen4)
python scripts/benchmark_efficiency.py \
    --dataset-cfg config/dataset/gen4.yaml \
    --budgets 0.0 0.20 0.33 0.50 1.0 \
    --warmup 50 --measured-windows 500 \
    --output outputs/efficiency/redy_rvt_1mpx.json

# Gen1
python scripts/benchmark_efficiency.py \
    --dataset-cfg config/dataset/gen1.yaml \
    --partition-split-32 1 \
    --budgets 0.0 0.20 0.33 0.50 1.0 \
    --warmup 50 --measured-windows 500 \
    --output outputs/efficiency/redy_rvt_gen1.json
```

---

## Motivating & Diagnostic Analyses

```bash
# 1. Trajectory residual distribution of full backbone
python scripts/analysis/trajectory_predictability.py \
    --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
    --dataset-cfg config/dataset/gen4.yaml \
    --data-root /path/to/gen4 \
    --output-dir outputs/analysis/trajectory_predictability

# 2. Recurrent state-freezing intervention and impact grid
python scripts/analysis/state_freezing_analysis.py \
    --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
    --dataset-cfg config/dataset/gen4.yaml \
    --data-root /path/to/gen4 \
    --output-dir outputs/analysis/state_freezing

# 3. Proxy fidelity of lightweight residual
python scripts/analysis/proxy_fidelity.py \
    --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
    --lightweight-checkpoint outputs/redy_rvt_1mpx/phase_b/lightweight_best.pt \
    --dataset-cfg config/dataset/gen4.yaml \
    --data-root /path/to/gen4 \
    --output-dir outputs/analysis/proxy_fidelity
```

---

## Acknowledgements

This codebase builds upon [RVT](https://github.com/uzh-rpg/RVT) for the base recurrent vision transformer architecture, event representation loading, and Prophesee evaluation protocol. We also thank the authors of [SAST](https://github.com/Peterande/SAST), [SMamba](https://github.com/YangNan-1/SMamba), and [EvRT-DETR](https://github.com/dmitry-torbunov/EvRT-DETR) for making their codebases publicly available.
