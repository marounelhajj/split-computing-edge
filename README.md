# Split Computing and Early Exiting on Edge Devices

Implementation for the VIPP 301 report: **"Split Computing and Early Exiting on Edge Devices — Methods, Applications, Critical Analysis, and Experimental Benchmarking"**

**Student:** Maroun El Hajj | **Supervisor:** Dr. Hassan Noura | **Institution:** AUB

---

## Overview

This repository implements:

| Component | Description |
|-----------|-------------|
| `SplitMobileNetV2` | MobileNetV2 partitioned at bottleneck blocks for split computing |
| `EarlyExitMobileNetV2` | MobileNetV2 with exit heads at layers 9 & 14 (joint training) |
| `EarlyExitDistilBERT` | DistilBERT with per-layer classifiers + entropy-based stopping |
| Compression utilities | 8-bit / 4-bit quantization + learned bottleneck autoencoder |
| Bandwidth simulator | Models Eq. (1): T_E2E = T_head + T_net + r_k·S_k/B + T_tail |
| Experiment scripts | Reproduce Tables 4–7 from the report |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
python main.py
```

This trains both models and then runs all four experiments.

### 3. Skip training (use pre-trained weights)

```bash
python main.py --skip_train
```

---

## Individual commands

### Training

```bash
# Train full MobileNetV2 on CIFAR-10 (50 epochs)
python -m train.train_mobilenet --mode full --epochs 50

# Train early-exit MobileNetV2 on CIFAR-10
python -m train.train_mobilenet --mode earlyexit --epochs 50

# Train DistilBERT early-exit on SST-2
python -m train.train_distilbert --epochs 3
```

### Experiments

```bash
# Table 4: split point analysis
python -m experiments.split_point_analysis --weights results/mobilenetv2_full.pt

# Table 5: feature compression at k=5
python -m experiments.compression_analysis --weights results/mobilenetv2_full.pt

# Table 6: early exiting — MobileNetV2
python -m experiments.early_exit_mobilenet --weights results/mobilenetv2_earlyexit.pt

# Table 7: early exiting — DistilBERT
python -m experiments.early_exit_distilbert --weights results/distilbert_earlyexit.pt
```

---

## Project Structure

```
.
├── main.py                          # Full pipeline entry point
├── requirements.txt
├── models/
│   ├── mobilenetv2_split.py         # Split computing model (Table 4)
│   ├── mobilenetv2_earlyexit.py     # Early-exit model (Table 6)
│   └── distilbert_earlyexit.py      # DistilBERT exits (Table 7)
├── utils/
│   ├── compression.py               # Quantization + AE bottleneck (Table 5)
│   ├── bandwidth_sim.py             # T_E2E = T_head + T_net + r·S/B + T_tail
│   └── profiling.py                 # FLOPs, latency measurement
├── train/
│   ├── train_mobilenet.py
│   └── train_distilbert.py
├── experiments/
│   ├── split_point_analysis.py      # → results/table4_split_analysis.txt
│   ├── compression_analysis.py      # → results/table5_compression.txt
│   ├── early_exit_mobilenet.py      # → results/table6_early_exit_mobilenet.txt
│   └── early_exit_distilbert.py     # → results/table7_early_exit_distilbert.txt
└── results/                         # Generated weights + experiment outputs
```

---

## Key Equations Implemented

| Equation | Location |
|----------|----------|
| T_E2E(k) = T_head + T_net + r_k·S_k/B + T_tail | `utils/bandwidth_sim.py` |
| L_KD = α·L_task + (1-α)·τ²·KL(q^S ∥ q^T) | reference (training) |
| L_rec = ‖z − ẑ‖² | `utils/compression.py` |
| L_joint = Σ λᵢ·CE(ŷᵢ, y) | `models/mobilenetv2_earlyexit.py` |
| Exit if max_y p_i(y\|x) ≥ τ | `models/mobilenetv2_earlyexit.py` |
| Exit if H(p_i) ≤ η | `models/distilbert_earlyexit.py` |

---

## Bandwidth Scenarios (Section 9.1)

| Scenario | Bandwidth | Context |
|----------|-----------|---------|
| Low | 2 Mbps | Congested IoT |
| Medium | 20 Mbps | WiFi |
| High | 100 Mbps | Wired edge |

---

## Expected Results (from report, Raspberry Pi 4 / RTX 3060)

**Table 4 — Split point (no compression):**

| Split k | Feat (KB) | T_E2E Low | T_E2E Med | T_E2E High | Acc |
|---------|-----------|-----------|-----------|------------|-----|
| On-device | – | 312 ms | 312 ms | 312 ms | 91.8% |
| k=5 | 512 | 2108 ms | 266 ms | 113 ms | 91.8% |
| k=14 | 64 | 449 ms | 219 ms | 202 ms | 91.8% |

**Table 5 — Compression at k=5 (20 Mbps):**

| Method | r_k | T_E2E | Acc |
|--------|-----|-------|-----|
| None | 1.00 | 266 ms | 91.8% |
| 8-bit quant | 0.50 | 163 ms | 91.5% |
| AE bottleneck | 0.10 | 99 ms | 89.3% |

**Table 6 — Early exiting (MobileNetV2, τ=0.90):**

| Exit | Exit rate | Avg FLOPs | Acc |
|------|-----------|-----------|-----|
| Exit 1 (layer 9) | 42% | 98 M | 88.1% |
| Exit 2 (layer 14) | 31% | 187 M | 90.6% |
| Full | 27% | 312 M | 91.8% |
| **Average** | | **183 M** | **90.7%** |

**Table 7 — Early exiting (DistilBERT, η=0.3):**

| | Avg layers | Speedup | Acc |
|-|-----------|---------|-----|
| With exits | 4.1 | 1.46× | 91.6% |
| Full model | 6.0 | 1.00× | 92.1% |
