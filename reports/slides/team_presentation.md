---
marp: true
theme: default
paginate: true
---

# Violence & Anomaly Alert System for Surveillance Cameras
### Deep Learning Final Project — Track 1 (Application), Topic 7

- **Dataset:** UCF-Crime (1,900 CCTV videos, 13 anomaly classes + Normal) · Cross-dataset: RWF-2000
- **Models:** R(2+1)D-18 · I3D-R50 · Video Swin-T · X3D-S · MobileNetV3-GRU
- **Team:** TV1 · TV2 · TV3 (`quocnv214926`) · TV4

---

## 1. Problem & product goals *(Team / TV1)*

- **Real-world problem:** security staff watching many cameras at once easily miss violence, fire/explosions or theft.
- **End-to-end system goals:**
  1. Accept uploaded video / webcam / RTSP camera.
  2. Score anomalies in real time (16-frame snippets ≈ 1–2 s) + classify the event type.
  3. Post-processing (moving average + hysteresis) → alert, save snapshot/clip & SQLite log.
- **Evaluation criteria:** frame-level ROC-AUC ($\ge 75\text{–}80\%$), normal-video FPR ($\le 5\text{–}10\%$), real-time FPS ($\ge 25$), latency (ms), VRAM/RAM.

---

## 2. UCF-Crime data & preprocessing *(TV1 — placeholder)*

- **Kaggle version (`odins0n/ucf-crime-dataset`):** 1,377,653 PNG images at `64×64`, 1 in 10 frames sampled (~3 fps), 127.6 hours of CCTV.
- **Fixed video-level split:** 1,449 train · 161 val · 290 test (111,308 test frames, 7.68% anomalous).
- **Deployment domain gap:** the app downsizes real video frames to `64×64` before resizing to `112×112`, exactly as in training.
- *(TV1 inserts EDA figures: `results/figures/eda/class_distribution.png`, `sample_frames.png`)*

---

## 3. Method & shared training framework *(TV3)*

- **Unified protocol (`configs/base.yaml`, `src/train.py`, `src/utils/model_io.py`):**
  - Every backbone shares the splits, Kinetics transform, AdamW + warm-up + cosine, AMP FP16, gradient accumulation, early stopping and the `format: 1` checkpoint contract.
- **Two training modes on the same backbone:**
  1. **Clip classification (`cls`):** 14-class fine-tuning → $s = 1 - P(\text{Normal})$, also gives the **event type** for the app.
  2. **Weakly-supervised MIL (`mil`):** snippet features → $S$ segments → **MIL ranking loss** (Sultani 2018):
     $$\mathcal{L}_{\text{MIL}} = \max(0, 1 - \max s_a + \max s_n) + \lambda_1 \text{Smooth}(s_a) + \lambda_2 \text{Sparse}(s_a)$$
  3. **RTFM extension (`RTFMMILHead`):** multi-scale dilated temporal conv ($d=1,2,4$) + top-$k$ + feature magnitude separability.
- **No test leakage:** epochs, MIL heads and hyper-parameters are selected on val only.

---

## 4. Model M3: Video Swin-T (`swin3d_t`) *(TV3)*

- **Architecture:** 3D shifted-window self-attention pretrained on Kinetics-400 (27.86M params, 768-d), with automatic Kinetics ↔ ImageNet normalisation inside `Swin3DBackbone`.
- **Resource budget:** `batch_size=8 × grad_accum=2`, `lr=5e-5`, AMP FP16 → only **2.94 GB VRAM** for training on a T4.
- **Inference speed (Tesla T4, FP32, batch=1):** **19.19 ms/snippet** (p95 = 19.43 ms) · **834 FPS** · 219 MB VRAM.

![Swin-T training & MIL](../../results/figures/tv3_training_curves.png)

---

## 5. M3 Video Swin-T results: `cls` vs. `MIL` *(TV3)*

| Model / mode | Frame AUC ↑ | FPR@0.5 ↓ | Normal FPR@0.5 ↓ | FPR@TPR90 ↓ |
|---|---:|---:|---:|---:|
| M1 R(2+1)D-18 K400 (MIL baseline) | 0.7831 | **0.1163** | **0.0184** | 0.5248 |
| M3 Video Swin-T (`cls`, epoch 4) | 0.7728 | 0.2841 | 0.1084 | 0.5242 |
| **M3 Video Swin-T (`mil`, selected on val)** | **0.7887** | 0.1674 | 0.0384 | **0.4876** |

- **MIL on fine-tuned features:** **+1.6 AUC points** and **~3× lower normal FPR** (`10.84% → 3.84%`).
- Largest gains on hard classes: `Robbery` (+11.3), `Shoplifting` (+6.8), `Fighting` (+3.8).

![Per-class AUC on 13 anomaly classes](../../results/figures/tv3_per_class_auc.png)

---

## 5b. Swin-T & MIL head ablations *(TV3)*

| Experiment | Variant | Frame AUC |
|---|---|---:|
| Backbone fine-tuning (MIL) | Frozen K400 → **Full fine-tuning** | 0.754 → **0.789** |
| Reducing overfitting (`cls`) | Full → **Partial stages 3–4 + label smoothing 0.1** | 0.773 → **0.784** |
| MIL head (selected on val) | **MLP S=32 AdamW** / RTFM S=32 / RTFM S=64 | **0.789** / 0.762–0.791 / 0.770 |

- Configurations selected **on val only** → MLP S=32 AdamW 5e-4: AUC 0.789, **normal FPR@0.5 = 3.8%**.
- RTFM (temporal conv + top-k) is lr-sensitive and does not consistently beat the MLP on 64×64 @ 3 fps features; 64 segments do not help.

---

## 6. Alert threshold by target FPR & handover to TV4 *(TV3)*

- Threshold calibration (`src/select_threshold.py`) matches the app's **moving average (`sw=3`) + hysteresis (`trigger=3`)** in `app/alerts.py`.
- **Leak-free:** thresholds are chosen on the **80 Normal val videos**, verified once on the 290 test videos (false alarms/hour, video TPR).
- Recommended: **1% val target + smoothing 3 + hysteresis** → test normal FPR **8.5%**, **82%** of anomalous videos alerted, **3.3 false alarms/hour**.
- MIL scores are saturated (≈ 0 or 1): thresholds collapse near 0 and the val → test transfer is loose (1% → 8.5%) — limitation, only 80 Normal val videos.
- **Deployment conclusion:** no shared hard 0.5 threshold — the app reads a per-model threshold from `results/tables/thresholds.json`.

![Alert threshold trade-off](../../results/figures/tv3_threshold_tradeoff.png)

---

## 7. Explainability: Swin3D token Grad-CAM *(TV3)*

- **Spatio-temporal token Grad-CAM** on `net.norm` (`8×4×4` grid), w.r.t. the anomaly log-odds (avoids gradient saturation) + per-frame temporal weights.
- **TP `Explosion022`:** the score jumps to 1.0 exactly at the explosion; attention on the flash/smoke region. **FN** cases are short, distant actions blurred at 64×64; **FP** cases come from sudden lighting/camera changes.

![Grad-CAM Video Swin-T MIL](../../results/figures/explain/TP_Explosion022_x264_swin3d_t_mil_explain.png)

---

## 8. Summary of the 5 models & Pareto plot *(TV2 — placeholder)*

- *(TV2 inserts the summary table of 5 models × {cls, mil} × {FP32, FP16, ONNX}: AUC · FPR · FPS · latency · VRAM · size)*
- *(TV2 inserts the AUC vs FPS Pareto plot + bootstrap confidence intervals + RWF-2000 cross-dataset results)*

---

## 9. Application, ONNX optimisation & demo *(TV4 — placeholder)*

- **Real-time pipeline:** `VideoSource` (thread reading file/webcam/RTSP) → `SlidingWindowInference` → `HysteresisAlert` → `EventRecorder` (SQLite + WebM clips + Telegram) → Streamlit dashboard v2.
- **Deployment optimisation:** ONNX FP32/FP16 export + INT8 quantisation (`src/export_onnx.py`), `Dockerfile` packaging.
- *(TV4 shows the 3–5 minute demo video & alert delay / false alarms per hour measurements)*

---

## 10. Limitations, ethics & future work *(Team)*

- **Limitations:** `64×64 @ 3 fps` training images make subtle/distant actions hard (`Robbery`, `Shoplifting`, `Fighting`); shaky or changing lighting causes some false alarms; threshold calibration on only 80 Normal val videos.
- **Ethics & privacy:** the system only **assists security staff** (human-in-the-loop), performs no face/identity recognition, and stores only time-limited event clips.
- **Future work:** train on higher-resolution video (224px), RTFM/UR-DMU-style architectures with stronger features, multimodal cues (audio/context).
