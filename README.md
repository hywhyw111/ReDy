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

### Gen1 & 1Mpx

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">Params<br>(M)</th>
      <th colspan="3" align="center">Gen1</th>
      <th colspan="3" align="center">1Mpx</th>
    </tr>
    <tr>
      <th align="center">mAP (%)</th>
      <th align="center">FLOPs (G)</th>
      <th align="center">Latency (ms)</th>
      <th align="center">mAP (%)</th>
      <th align="center">FLOPs (G)</th>
      <th align="center">Latency (ms)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">RVT-B</td>
      <td align="center">18.5</td>
      <td align="center">47.2<sub>±0.1</sub></td>
      <td align="center">3.5</td>
      <td align="center">12.5<sub>±0.3</sub></td>
      <td align="center">47.4<sub>±0.1</sub></td>
      <td align="center">10.3</td>
      <td align="center">14.7<sub>±0.4</sub></td>
    </tr>
    <tr>
      <td align="left">Lightweight RVT</td>
      <td align="center">4.8</td>
      <td align="center">44.0<sub>±0.1</sub></td>
      <td align="center">1.4</td>
      <td align="center">7.5<sub>±0.1</sub></td>
      <td align="center">43.6<sub>±0.2</sub></td>
      <td align="center">4.1</td>
      <td align="center">8.2<sub>±0.2</sub></td>
    </tr>
    <tr>
      <td align="left"><b>ReDy<sup>RVT</sup>-20%</b></td>
      <td align="center">18.9</td>
      <td align="center"><b>47.0</b><sub>±0.1</sub></td>
      <td align="center"><b>2.1</b> <sub>(↓40%)</sub></td>
      <td align="center"><b>8.5</b><sub>±0.1</sub> <sub>(↓32%)</sub></td>
      <td align="center"><b>47.2</b><sub>±0.2</sub></td>
      <td align="center"><b>6.1</b> <sub>(↓41%)</sub></td>
      <td align="center"><b>9.6</b><sub>±0.2</sub> <sub>(↓35%)</sub></td>
    </tr>
    <tr>
      <td align="left"><b>ReDy<sup>RVT</sup>-33%</b></td>
      <td align="center">18.9</td>
      <td align="center">47.1<sub>±0.2</sub></td>
      <td align="center">2.5 <sub>(↓29%)</sub></td>
      <td align="center">9.5<sub>±0.1</sub> <sub>(↓24%)</sub></td>
      <td align="center">47.3<sub>±0.2</sub></td>
      <td align="center">7.5 <sub>(↓27%)</sub></td>
      <td align="center">10.9<sub>±0.2</sub> <sub>(↓26%)</sub></td>
    </tr>
    <tr>
      <td align="left"><b>ReDy<sup>RVT</sup>-50%</b></td>
      <td align="center">18.9</td>
      <td align="center">47.4<sub>±0.2</sub></td>
      <td align="center">3.1 <sub>(↓11%)</sub></td>
      <td align="center">10.1<sub>±0.1</sub> <sub>(↓19%)</sub></td>
      <td align="center">47.6<sub>±0.2</sub></td>
      <td align="center">9.2 <sub>(↓11%)</sub></td>
      <td align="center">11.8<sub>±0.1</sub> <sub>(↓20%)</sub></td>
    </tr>
    <tr>
      <td align="left">SAST-CB</td>
      <td align="center">18.9</td>
      <td align="center">48.2<sub>±0.2</sub></td>
      <td align="center">2.4</td>
      <td align="center">26.8<sub>±0.3</sub></td>
      <td align="center">48.7<sub>±0.3</sub></td>
      <td align="center">6.4</td>
      <td align="center">28.4<sub>±0.2</sub></td>
    </tr>
    <tr>
      <td align="left"><b>ReDy<sup>SAST-CB</sup>-20%</b></td>
      <td align="center">19.3</td>
      <td align="center"><b>48.0</b><sub>±0.3</sub></td>
      <td align="center"><b>1.9</b> <sub>(↓21%)</sub></td>
      <td align="center"><b>12.8</b><sub>±0.3</sub> <sub>(↓52%)</sub></td>
      <td align="center"><b>48.4</b><sub>±0.1</sub></td>
      <td align="center"><b>5.4</b> <sub>(↓16%)</sub></td>
      <td align="center"><b>14.3</b><sub>±0.2</sub> <sub>(↓50%)</sub></td>
    </tr>
    <tr>
      <td align="left">SMamba</td>
      <td align="center">16.7</td>
      <td align="center">50.4<sub>±0.2</sub></td>
      <td align="center">2.4</td>
      <td align="center">41.7<sub>±0.3</sub></td>
      <td align="center">49.3<sub>±0.3</sub></td>
      <td align="center">7.4</td>
      <td align="center">45.2<sub>±0.4</sub></td>
    </tr>
    <tr>
      <td align="left"><b>ReDy<sup>SMamba</sup>-20%</b></td>
      <td align="center">17.1</td>
      <td align="center"><b>50.2</b><sub>±0.3</sub></td>
      <td align="center"><b>1.9</b> <sub>(↓21%)</sub></td>
      <td align="center"><b>18.7</b><sub>±0.2</sub> <sub>(↓55%)</sub></td>
      <td align="center"><b>49.1</b><sub>±0.3</sub></td>
      <td align="center"><b>5.6</b> <sub>(↓24%)</sub></td>
      <td align="center"><b>19.3</b><sub>±0.2</sub> <sub>(↓57%)</sub></td>
    </tr>
    <tr>
      <td align="left">EvRT-DETR-T</td>
      <td align="center">34.4</td>
      <td align="center">51.6<sub>±0.3</sub></td>
      <td align="center">15.2</td>
      <td align="center">13.7<sub>±0.2</sub></td>
      <td align="center">49.5<sub>±0.3</sub></td>
      <td align="center">43.2</td>
      <td align="center">16.8<sub>±0.2</sub></td>
    </tr>
    <tr>
      <td align="left"><b>ReDy<sup>EvRT-DETR</sup>-20%</b></td>
      <td align="center">37.4</td>
      <td align="center"><b>51.3</b><sub>±0.2</sub></td>
      <td align="center"><b>5.1</b> <sub>(↓66%)</sub></td>
      <td align="center"><b>9.6</b><sub>±0.3</sub> <sub>(↓30%)</sub></td>
      <td align="center"><b>49.3</b><sub>±0.3</sub></td>
      <td align="center"><b>14.8</b> <sub>(↓66%)</sub></td>
      <td align="center"><b>12.1</b><sub>±0.2</sub> <sub>(↓28%)</sub></td>
    </tr>
  </tbody>
</table>

### eTraM (20% Full Backbone Budget)

<table>
  <thead>
    <tr>
      <th align="left">Method</th>
      <th align="center">mAP (%)</th>
      <th align="center">FLOPs (G)</th>
      <th align="center">Latency (ms)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">RVT-B</td>
      <td align="center">29.5<sub>±0.2</sub></td>
      <td align="center">10.3</td>
      <td align="center">13.1<sub>±0.4</sub></td>
    </tr>
    <tr>
      <td align="left"><b>ReDy<sup>RVT</sup></b></td>
      <td align="center"><b>29.4</b><sub>±0.1</sub></td>
      <td align="center"><b>6.2</b> <sub>(↓40%)</sub></td>
      <td align="center"><b>9.4</b><sub>±0.2</sub> <sub>(↓28%)</sub></td>
    </tr>
    <tr>
      <td align="left">SAST-CB</td>
      <td align="center">30.0<sub>±0.2</sub></td>
      <td align="center">6.2</td>
      <td align="center">28.8<sub>±0.3</sub></td>
    </tr>
    <tr>
      <td align="left"><b>ReDy<sup>SAST</sup></b></td>
      <td align="center"><b>29.7</b><sub>±0.2</sub></td>
      <td align="center"><b>5.3</b> <sub>(↓15%)</sub></td>
      <td align="center"><b>15.6</b><sub>±0.3</sub> <sub>(↓46%)</sub></td>
    </tr>
    <tr>
      <td align="left">SMamba</td>
      <td align="center">32.6<sub>±0.2</sub></td>
      <td align="center">6.6</td>
      <td align="center">32.1<sub>±0.2</sub></td>
    </tr>
    <tr>
      <td align="left"><b>ReDy<sup>SMamba</sup></b></td>
      <td align="center"><b>32.4</b><sub>±0.2</sub></td>
      <td align="center"><b>5.4</b> <sub>(↓18%)</sub></td>
      <td align="center"><b>15.7</b><sub>±0.2</sub> <sub>(↓51%)</sub></td>
    </tr>
  </tbody>
</table>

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
