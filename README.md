# 🌿 PhytoVision: A Quantized Edge Framework for Plant Pathology and Remediation

An offline, INT8-quantized deep learning framework that classifies foliar blights in **14.3 ms** on local edge hardware and prevents unnecessary chemical spraying via a **60% confidence Out-of-Distribution (OOD) safety gate** and local bio-safe remediation engine.

---

## 📌 Overview

Cloud-based plant disease apps fail in rural agricultural fields lacking reliable internet and incur recurring API costs. **PhytoVision** solves this by executing a compressed **2.59 MB** MobileNetV2 TensorFlow Lite model 100% locally on-device—paired with an algorithmic OOD rejection gate ($\tau = 0.60$) and an offline organic treatment database (`remediation_db.json`).

### Key Highlights
* **100% Offline Edge Inference:** Runs locally with zero internet dependency, zero recurring API fees, and full on-device data privacy.
* **71.94% Model Compression:** Post-Training INT8 Quantization shrinks the model footprint from **9.23 MB** (FP32) down to **2.59 MB** with $\le 1.00\%$ accuracy drop.
* **Real-Time Latency:** Executes in **14.3 ms** per image (**69.9 FPS**) using only **64.2 MB** RAM on standard CPU hardware.
* **OOD Safety Gate ($\tau = 0.60$):** Blocks **98.0% (49/50)** of non-leaf distractors (soil, weeds, torn foliage) from triggering false disease alarms or chemical spray advice.
* **Closed-Loop Organic Remediation:** Maps verified diagnoses directly to non-toxic, bio-safe treatments (e.g., 0.5% cold-pressed neem oil spray) via a local JSON knowledge base.

---

## ⚙️ System Architecture & Pipeline

1. **Input Preprocessing:** Standardizes captured leaf images into `224 × 224 × 3` tensors.
2. **Edge Neural Backbone:** Frozen ImageNet-pretrained **MobileNetV2** backbone with `GlobalAveragePooling2D`, `Dropout (0.20)`, and a 3-class `Softmax` head (*Early Blight*, *Late Blight*, *Healthy*).
3. **Post-Training INT8 Quantization:** Calibrated on 100–150 real leaf images via affine quantization ($q = \text{round}(r / S) + Z$).
4. **Algorithmic Safety Gate ($\tau = 0.60$):** Rejects predictions below 60.0% Softmax confidence and prompts image recapture.
5. **Offline Remediation Engine:** Queries `remediation_db.json` to display organic dosage and application schedules without server calls.

---

## 📊 Benchmarks & Validation

### 1. FP32 vs. INT8 Quantization (300 Balanced Test Images)
| Model Variant | Footprint | Early Blight | Late Blight | Healthy | Overall Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 Baseline** | 9.23 MB | 96% | 94% | 98% | **96.00%** |
| **INT8 Quantized** | **2.59 MB** | 95% | 93% | 97% | **95.00%** |

### 2. Local Edge Runtime Performance (Intel i5-1135G7 Host, 100 Timed Passes)
| Metric | Value |
| :--- | :--- |
| **Inference Latency** | **14.3 ms** |
| **Throughput** | **69.9 FPS** |
| **Peak Memory (RAM)** | **64.2 MB** |
| **Model Footprint** | **2.59 MB** (-71.94%) |

### 3. Out-of-Distribution (OOD) Safety Gate Evaluation (50 Non-Leaf Samples)
* **Threshold Sweep Range:** $\tau \in [0.40, 0.80]$
* **Optimal Threshold:** $\tau = 0.60$ (Peak F1-score: **0.944**)
* **Anomalies Blocked:** **49 / 50 (98.0% rejection rate)** across weeds, bare soil, and torn foliage
* **Mean Confidence on OOD Inputs:** **41.4%** (safely intercepted below the 0.60 gate)

---

## 🛠️ Tech Stack

* **Language:** Python 3.10
* **Deep Learning & Edge Runtime:** TensorFlow / TensorFlow Lite (`v2.14.0`), MobileNetV2
* **Data & Numerical Processing:** NumPy
* **Interactive Console:** Streamlit
