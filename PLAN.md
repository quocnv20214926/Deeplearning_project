# Topic 7 — Violence & Anomaly Alert System for Surveillance Cameras
*Deep Learning final project — **Application Track***

**Problem:** spatio-temporal video classification / video anomaly detection
**Models:** 3D-CNN (I3D, R(2+1)D) or Video Swin Transformer
**Data:** UCF-Crime (Kaggle: odins0n/ucf-crime-dataset)
**Metrics:** frame-level ROC-AUC, false positive rate (FPR), FPS

> **Application-track focus:** the final product is **an application that runs end to end** (video/stream in → detection → alert), not a race for SOTA. The model must be *accurate enough* (reasonable AUC, low FPR to avoid false alarms) and *fast enough* (real time). The contribution lies in the complete pipeline, the speed/accuracy trade-off, the user experience and a convincing demo.

---

## 0. Course requirements (per the *Final Project Guidelines*)
Track 1 — Application Track asks the team to:
1. **Pose a real-world problem** → CCTV monitoring, reducing the load on security staff.
2. **Download & preprocess a specific open dataset** → UCF-Crime (Kaggle); *other suitable datasets may be added*.
3. **Adapt & fine-tune DL architectures** → fine-tune Kinetics-pretrained 3D-CNNs (R(2+1)D / I3D) and Video Swin, not just use off-the-shelf models.
4. **Evaluate practical metrics**, including **inference latency**, **memory footprint** and **domain accuracy** → frame-level ROC-AUC, FPR, FPS + latency (ms), VRAM/RAM, model size.
5. **Demonstrate real-world value** with a representative dataset and standard metrics → application demo + tests on out-of-dataset videos.

**Deliverables:** report, slides, source code (submission link to be announced). The brief does not mandate a demo app or a specific deadline → the app *illustrates real-world value* and is kept compact (Streamlit), without over-investing relative to the modelling and evaluation work.

---

## 1. Product goal (user story)
*A security guard watches many cameras and cannot look at all of them continuously.* The system:
1. Accepts a **video upload**, a **webcam** or an **RTSP/IP camera stream**.
2. Produces a **real-time anomaly score** for every ~1–2-second segment.
3. When the score stays above the threshold for N seconds → **alert** (popup/sound, optionally Telegram), with the **predicted event type** (Fighting, Robbery, Explosion…).
4. Keeps an **event log**: time, type, confidence, snapshot + short clip.
5. Dashboard: the running video + score-over-time chart + event list.

**Success criteria (reference)**
| Criterion | Target |
|---|---|
| Frame-level ROC-AUC (UCF-Crime test) | ≥ 75–80% |
| FPR on Normal videos | ≤ 5–10% |
| Speed | ≥ 25 FPS (real time) on a consumer GPU; also report CPU FPS |
| Latency per snippet | report ms (mean / p95) |
| Memory footprint | peak inference VRAM, RAM, model file size (MB) |
| Alert delay | ≤ 2–3 seconds after the event starts |

---

## 2. Survey (summary)

### 2.1. Data — important notes
| | Kaggle version (odins0n) | Original UCF-Crime |
|---|---|---|
| Format | **64×64** PNG images, **1 in 10 frames** (~3 fps) | 1,900 videos, 320×240, 30 fps (~100 GB) |
| Size | 1,266,345 train images, 111,308 test images (~11.8 GB) | 1,610 train / 290 test |
| Classes | 13 anomaly types + Normal | same |
| Labels | Per video (folder) | Test has **temporal labels** (start/end frames) |

- Frame-level AUC requires `Temporal_Anomaly_Annotation_for_Testing_Videos.txt` from the original release → map image *k* ↔ frame ≈ *10k*.
- **Domain shift at deployment:** the models learn on 64×64 @ 3 fps, while the app receives real 30 fps high-resolution video → the app must **preprocess exactly as in training** (sample 1/10 frames, downscale to the training resolution, then upsample to the input size). This must be stated clearly in the report.

### 2.2. Modelling approaches
| Approach | Pros | Cons | Used in the app? |
|---|---|---|---|
| **Fine-tune a 3D-CNN/Swin clip classifier** (video-level labels) | Directly meets the *fine-tune* requirement; also gives the **event type** | Noisy labels (anomalous videos contain many normal segments) | ✔ **Main model #1** + event-type classification |
| **Weakly-supervised MIL** (features from the fine-tuned backbone → scoring head) | Standard on UCF-Crime, good AUC, very light head | Anomaly score only | ✔ **Main model #2** — compared with #1 |
| CLIP / VLM (VadCLIP…) | Highest AUC | Out of scope, heavy | ✘ (survey only) |

**Reference AUCs (I3D, papers):** MIL ~80%, RTFM ~84%, UR-DMU ~87% → with 64×64 data, a realistic expectation is **75–82%**.

### 2.3. Models to evaluate (team of 4)
Each member **owns one model family** and trains it under the **same protocol** (same splits, same preprocessing, same `evaluate.py`) for a fair comparison.

| # | Model | Family | Params | Role in the comparison | Pretrained source |
|---|---|---|---|---|---|
| M1 | **R(2+1)D-18** | factorised spatial/temporal 3D-CNN | ~31M | 3D-CNN baseline, light | `torchvision` (K400) |
| M2 | **I3D-R50** | inflated 3D-CNN | ~28M | Standard backbone of VAD papers | PyTorchVideo (K400) |
| M3 | **Video Swin-T** | video Transformer | ~28M (high FLOPs) | Expected to be the most accurate | `torchvision swin3d_t` (K400) |
| M4 | **X3D-S** / **MoViNet-A0** | efficient 3D-CNN for mobile/edge | ~2–4M | Light model for real-time/CPU deployment | PyTorchVideo / TF-Hub→PyTorch |
| (B0) | MobileNetV3 + GRU (2D CNN + RNN) | non-3D baseline | ~3–5M | Shows the benefit of 3D spatio-temporal models | `torchvision` (ImageNet) |

**Each model runs in 2 modes** (fine-tune requirement + the VAD task):
- **(a) Clip classification fine-tuning**: Normal vs Anomaly + 14 classes → anomaly score = 1 − P(Normal).
- **(b) MIL head** on the features of the fine-tuned backbone (32 segments/video, MIL ranking loss).

**Shared experiments (each member on their own model, results merged):**
1. Input resolution: 112 vs 160/224.
2. Clip length: 8 vs 16 frames.
3. Frozen backbone vs full fine-tuning vs fine-tuning the last few blocks.
4. Deployment optimisation: FP32 → FP16 → ONNX Runtime → (INT8 quantisation for M1/M4).

→ Central result of the report: an **AUC vs FPS Pareto plot** (marker size = VRAM) and a summary table of 5 models × 2 modes → choose the deployment model for GPU and for CPU/edge.

---

## 3. System architecture

```
[Source: file / webcam / RTSP]
        │  OpenCV frame reader (separate thread)
        ▼
[Sliding buffer] sample 1/10 frames, group 16 frames → 1 snippet (stride 8)
        ▼
[3D backbone (frozen, FP16/ONNX)] → features
        ├─► [MIL head]  → anomaly score s ∈ [0,1]
        └─► [Classifier head] → event type (top-1)
        ▼
[Post-processing] smoothing (moving average) + threshold + hysteresis (≥ N consecutive snippets)
        ▼
[Alerts & log]  popup / Telegram, save snapshot + clip, SQLite/CSV
        ▼
[Streamlit/Gradio UI]  video + real-time score chart + event table
```

**Stack:** PyTorch, torchvision/PyTorchVideo, OpenCV, ONNX Runtime (optionally TensorRT), Streamlit (or Gradio), SQLite, Docker for packaging.

---

## 4. Evaluation
**Model evaluation (offline, UCF-Crime test):**
- Frame-level ROC-AUC (pooled) + per-class AUC; ROC curves.
- FPR at the threshold used in the app, on Normal videos; FPR @ TPR = 90%.
- Accuracy / confusion matrix for the event-type classifier.

**System evaluation (the focus of the application track):**
- **Memory footprint:** parameter count, file size (MB), peak VRAM (`torch.cuda.max_memory_allocated`), process RAM — per backbone and per format (FP32/FP16/ONNX/INT8 when available).
- **Inference latency** per snippet (ms, mean/p95).
- **End-to-end FPS** (frame read → alert), batch = 1, with warm-up; state GPU/CPU. Compare PyTorch FP32 vs FP16 vs ONNX.
- **Alert delay** (seconds from the true event start to the alert).
- **False alarms per hour** on long Normal videos → threshold selection.
- Tests on **out-of-dataset videos** to assess generalisation, with failure-case analysis. Extra datasets are allowed: **RWF-2000** (CCTV fights) or part of **XD-Violence** as a cross-dataset test set, or the full-resolution original UCF-Crime videos.
- **Final summary table:** Backbone | AUC | FPR | FPS | Latency (ms) | VRAM (MB) | Size (MB) → choose the deployment model.

---

## 5. Work plan & assignment (4 people, ~7 weeks)

> Detailed per-member tasks, milestones and owners of each deliverable: see **[TASKS.md](TASKS.md)**.

### 5.1. Roles
Each member = **1 model family** (DL part, split evenly) + **1 system area** (application part).

| Member | Model | System area |
|---|---|---|
| **TV1** | M1 R(2+1)D-18 + B0 (MobileNetV3+GRU) | **Data**: download, temporal label mapping, `dataset.py`, shared dataloader, EDA |
| **TV2** | M2 I3D-R50 | **Evaluation & benchmark**: `evaluate.py` (AUC, FPR, per-class AUC), FPS/latency/VRAM measurement, tables & Pareto plot, cross-dataset test (RWF-2000) |
| **TV3** | M3 Video Swin-T | **Training framework & MIL**: shared `train.py` (yaml config, wandb logging), MIL head + loss, checkpoint management |
| **TV4** | M4 X3D-S / MoViNet-A0 | **Application & deployment**: real-time inference, ONNX/FP16/INT8 export, Streamlit app, alerts, Docker |

Shared work: everyone writes the report sections on their model + area; slides follow the same structure; TV2 consolidates the results, TV4 produces the demo video. Short weekly meetings to lock the experimental protocol (no split/preprocessing changes midway).

### 5.2. Weekly schedule
| Week | TV1 (Data + M1/B0) | TV2 (Eval + M2) | TV3 (Train/MIL + M3) | TV4 (App + M4) | Team milestone |
|---|---|---|---|---|---|
| 1 | Download data, map labels, EDA, `dataset.py` | Design `evaluate.py`, find & prepare RWF-2000 | `train.py` skeleton + config, wandb | UI wireframe, video/RTSP reader + sliding buffer | **Protocol & repo locked** |
| 2 | Fine-tune M1 (clip cls) | Finish `evaluate.py`, FPS/VRAM tools; evaluate M1 | MIL head + loss, test on M1 features | Inference CLI pipeline with M1 | **M1 baseline end to end** |
| 3 | Train B0; M1 MIL mode | Fine-tune M2 (clip cls) | Fine-tune M3 (clip cls) | Fine-tune M4 (clip cls) | All models in mode (a) |
| 4 | Resolution / clip-length ablation (M1) | M2 MIL mode; ablation | M3 MIL mode; frozen vs full ablation | M4 MIL mode; Streamlit app v1 | **Results table v1** |
| 5 | Per-class error analysis, score-over-time plots | FP32/FP16/ONNX benchmark for all 5 models; Pareto | Tune the best model; FPR-based threshold | ONNX/INT8 export, app v2 (webcam/RTSP, log, alerts) | **Deployment model chosen** |
| 6 | Out-of-dataset videos | RWF-2000 cross-dataset evaluation | Grad-CAM/attention explanations | Docker, README, final model integration | **Code freeze** |
| 7 | Report: data | Report: evaluation & comparison | Report: method & MIL | Report: system; demo video | **Submit report, slides, code** |

## 6. Repository layout
```
Deeplearning_project/
├── README.md · PLAN.md · TASKS.md · requirements.txt · Dockerfile · .gitignore
├── configs/        base.yaml (shared protocol) + m1_r2plus1d · m2_i3d · m3_swin3d · m4_x3d · b0_mobilenet_gru
├── data/           raw/ · annotations/ · processed/ · features/ · external/   (not committed)
├── docs/           kaggle.md (running on Kaggle)
├── notebooks/      01_eda · 05_explainability · Kaggle notebooks
├── scripts/        prepare_data.py (TV1) · run_all_benchmarks.py (TV2) · tune_mil.py · plot_tv3_results.py (TV3)
├── src/
│   ├── data/       annotations.py · ucf_crime.py · transforms.py · source.py · prepare.py (TV1) · mil_dataset.py (TV3)
│   ├── models/     r2plus1d · mobilenet_gru (TV1) · i3d (TV2) · swin3d (TV3) · x3d (TV4) · heads (TV3)
│   ├── losses/     mil_loss.py (TV3)
│   ├── utils/      metrics.py (TV2) · config.py · model_io.py (TV3) · seed.py
│   ├── train.py · train_mil.py · extract_features.py · select_threshold.py · explain.py   (TV3)
│   ├── evaluate.py · benchmark.py · visualize.py       (TV2)
│   └── export_onnx.py                                  (TV4)
├── app/            video_source · inference · alerts · live_video · streamlit_app   (TV4)
├── weights/        checkpoints (not committed)
├── results/        tables/ · figures/ · logs/ · predictions/
├── reports/        report/ · slides/ · demo/
└── tests/          unit tests per member
```
Each file starts with `[Owner: TVx]`.

## 7. Risks & mitigations
| Risk | Mitigation |
|---|---|
| 64×64 / 3 fps images → low AUC, domain shift on real video | Preprocess in the app exactly as in training; state the limitation; if time allows compare with I3D features from the original videos |
| Many false alarms | Smoothing + hysteresis + threshold chosen by FPR on Normal videos |
| Not real time | Light backbone (R(2+1)D, X3D), FP16/ONNX, larger stride, model in a separate thread |
| Limited GPU | Freeze the backbone, extract features once; train heads on Colab/Kaggle |
| No temporal labels in the Kaggle version | Download the annotation file from the original UCF-Crime page (CRCV, UCF) |

## 8. Ethics & privacy (to include in the report)
- The system only **assists** humans and takes no automatic action; a person always confirms alerts.
- Bias risks (context, resolution, camera colour); no identity recognition.
- Clips are stored for a limited time and only around events.

## References
- *Introduction to Deep Learning — Final Project Guidelines & Topic Catalog* (topic 7, Track 1).
- Sultani et al., *Real-world Anomaly Detection in Surveillance Videos*, CVPR 2018.
- Tian et al., *RTFM*, ICCV 2021 — https://arxiv.org/abs/2101.10030
- Zhou et al., *UR-DMU*, AAAI 2023 — https://arxiv.org/abs/2302.05160
- *Auditing Frame-Level AUC in WSVAD* (2026) — https://arxiv.org/abs/2608.11985
- Description of the Kaggle version (HF mirror) — https://huggingface.co/datasets/hibana2077/UCF-Crime-Dataset
