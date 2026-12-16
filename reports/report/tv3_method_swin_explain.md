# TV3 Report Sections — Method, Model M3 (Video Swin-T) & Explainability

> **Owner:** TV3 (`quocnv214926`) — Training framework & MIL + Model M3 Video Swin-T
> **Shared protocol:** `configs/base.yaml` — 16-frame clips (`frame_step=10`, ~3 fps), `112×112` input, Kinetics-400 normalisation, fixed split of 1,449 train / 161 val / 290 test videos (111,308 test frames).

---

## 1. Method & Shared Training Framework

### 1.1. Framework architecture & checkpoint contract
So that the five model families (M1 R(2+1)D-18, M2 I3D-R50, M3 Video Swin-T, M4 X3D-S, B0 MobileNetV3-GRU) are trained and evaluated fairly under one protocol, TV3 built a unified training system:
- **Inherited configuration (`src/utils/config.py`):** every model inherits `configs/base.yaml` through the `_base_` key, with flexible overrides via `--set` and the `CFG_OVERRIDES` environment variable (convenient on Kaggle/Colab without editing the base file).
- **Shared training loop (`src/train.py`):** `AdamW` with per-step linear warm-up + cosine decay, automatic `AMP` (FP16) on GPU, gradient accumulation (`grad_accum`) to keep an effective batch of 16 even for heavy models such as Swin-T, gradient clipping (`1.0`), early stopping on `val_clip_auc`, `--resume` support when a Kaggle session is interrupted, CSV + Weights & Biases logging.
- **Model & checkpoint contract (`src/utils/model_io.py`):** two standardised checkpoint formats (`format: 1`, `cls` and `mil`) so that TV2 (`evaluate.py`, `benchmark.py`) and TV4 (`app/inference.py`, `export_onnx.py`) call the same `load_model(cfg, mode, ckpt, device)`. The `backbone_ckpt` path inside a MIL checkpoint is stored relative to the repository and resolved across platforms (Kaggle Linux → local Windows/Docker).

### 1.2. Two training modes: clip classification vs. weakly-supervised MIL

#### Mode (a) — Clip classification fine-tuning (`cls`)
Each 16-frame clip inherits the label of its source video (14 classes: `NormalVideos` at index 0 and 13 anomaly classes) and is trained with cross-entropy and a Normal/Anomaly-balanced sampler (`make_balanced_sampler`). At inference the clip anomaly score is
$$s_{\text{cls}}(x) = 1 - P(\text{NormalVideos} \mid x)$$
and the 14-class `argmax` directly provides the **event type** (`Abuse`, `Arson`, `Explosion`, `Fighting`…) for TV4's alert application.

#### Mode (b) — Weakly-supervised MIL (`mil`)
The UCF-Crime training set only has video-level labels (an anomalous video several minutes long can contain >70% normal frames), so the `cls` mode suffers from substantial label noise. We therefore add a second stage based on **Multiple Instance Learning (Sultani et al., CVPR 2018)**:
1. Extract non-overlapping features for every 16-frame snippet (`src/extract_features.py`, stored as `float16`).
2. Pool each video's feature sequence into a fixed number of $S$ segments ($S=32$ or $64$) by segment averaging (`to_segments`).
3. Each training step (`src/train_mil.py`) draws a balanced bag of $B/2$ anomalous videos ($B_a$) and $B/2$ normal videos ($B_n$) and optimises the **MIL ranking loss** (`src/losses/mil_loss.py`):
$$\mathcal{L}_{\text{MIL}} = \max\Big(0,\; 1 - \max_{i} s_a^{(i)} + \max_{j} s_n^{(j)}\Big) + \lambda_1 \sum_{i=1}^{S-1} \big(s_a^{(i+1)} - s_a^{(i)}\big)^2 + \lambda_2 \sum_{i=1}^{S} s_a^{(i)}$$
The first term pushes the most anomalous segment of an anomalous video above the highest-scoring segment of a normal video by a margin of $1.0$; the second term ($\lambda_1 = 8\times 10^{-5}$) enforces **temporal smoothness**; the third term ($\lambda_2 = 8\times 10^{-5}$) enforces **sparsity**, since anomalies occupy only a small part of a video.

#### RTFM-style MIL head extension (`RTFMMILHead` + `rtfm_mil_loss`)
To address the limitations of an MLP that scores each segment independently (no temporal context, sensitive to a single noisy segment under `max`), TV3 also implemented an **RTFM-style (Tian et al., ICCV 2021)** variant in `src/models/heads.py` and `src/losses/mil_loss.py`:
- **Multi-scale dilated temporal convolution (MDC):** 4 parallel `Conv1d` branches with dilations $1, 2, 4$ and a $1\times 1$ residual connection (`LayerNorm(x + Drop(Proj(cat)))`) aggregate motion at several time scales while remaining compatible with online single-snippet inference (`S=1`).
- **Top-$k$ MIL + feature magnitude separability:** `max` is replaced by the mean of the top-$k$ segments with the largest feature norm $\|f\|_2$, combined with BCE on the top-$k$ segments and a feature-norm margin $\max(0, m - \overline{\|f_a\|}_{\text{top-}k} + \overline{\|f_n\|}_{\text{top-}k})$.

#### Model selection without test leakage
The val set (161 videos, split from Train) has no frame labels. Epochs are selected on `val_clip_auc` (cls) and MIL heads / hyper-parameters on `val_video_auc` (max segment score). **Test numbers are never used for any selection** (`scripts/tune_mil.py` ranks configurations by val only; a unit test enforces this). All test figures below are reported once, after selection.

---

## 2. Model M3 — Video Swin Transformer (`swin3d_t`)

### 2.1. Integration & memory optimisation
- **Architecture:** `torchvision.models.video.swin3d_t` pretrained on Kinetics-400 (27.86M parameters, 768-d output features). With a `16×112×112` input clip, the `patch_embed (2×4×4)` layer produces an `8×28×28` token grid that goes through 4 stages of 3D shifted-window self-attention (`8×7×7` windows), yielding a final `(8, 4, 4, 768)` feature map.
- **Normalisation mismatch:** the team's shared DataLoader normalises with Kinetics-400 statistics, whereas the `torchvision` `swin3d_t` weights expect ImageNet normalisation. `Swin3DBackbone` (`src/models/swin3d.py`) applies the equivalent linear transform inside `forward` (verified against the original `torchvision` forward to `atol=1e-4` by a unit test).
- **GPU budget:** `batch_size=8, grad_accum=2` (effective batch 16), `lr=5e-5`, `warmup_epochs=1`, AMP FP16 (peak training VRAM only **2.94 GB** on a T4), with optional `set_grad_checkpointing(True)` and `set_freeze("partial")` (freezes `patch_embed` + stages 1–2, fine-tunes only stages 3–4).

### 2.2. Results on the UCF-Crime test set (290 videos, 111,308 frames)

| Model / mode | Frame AUC ↑ | FPR@0.5 ↓ | Normal-video FPR@0.5 ↓ | FPR@TPR90 ↓ | Val video AUC |
|---|---:|---:|---:|---:|---:|
| M1 R(2+1)D-18 K400 — MIL (week 2 baseline) | 0.7831 | **0.1163** | **0.0184** | 0.5248 | 0.9122 |
| M3 Video Swin-T — `cls` fine-tuning (epoch 4) | 0.7728 | 0.2841 | 0.1084 | 0.5242 | 0.9536 |
| M3 Video Swin-T — fine-tuned + MIL (Sultani, Adagrad) | 0.7885 | 0.1921 | 0.0488 | 0.5003 | 0.9611 |
| **M3 Video Swin-T — fine-tuned + MIL (selected on val: MLP, AdamW 5e-4)** | **0.7887** | 0.1674 | 0.0384 | **0.4876** | **0.9617** |

**Key observations:**
1. **MIL on fine-tuned features helps clearly:** adding a MIL head on the fine-tuned Swin-T features raises **frame AUC by +1.6 points** (`0.7728 → 0.7887`, above the project target of 75–80%) and **more than halves the normal-video FPR@0.5** (`10.84% → 3.84%`, within the ≤ 5–10% target).
2. **Early overfitting in `cls` mode:** the training curves (`results/figures/tv3_training_curves.png`) show `train_acc` rising to `98.3%` at epoch 4 and `99.5%` at epoch 9, while `val_clip_auc` peaks at epoch 4 (`0.9363`) and then declines (`0.8873` at epoch 9), triggering early stopping. The direct cause is **clip label noise** (normal segments inside anomalous videos are labelled anomalous) combined with the low `64×64` image resolution. Section 2.4 shows that partial fine-tuning with label smoothing mitigates it.
3. **Inference performance (Tesla T4, batch=1, `16×112×112` clip, FP32):** 27.86M params · 120.4 MB · 219.1 MB VRAM · **19.19 ms/snippet** (p95 = 19.43 ms) · 52.1 clips/s (**834.0 effective FPS** on GPU), comfortably above the ≥ 25 FPS real-time requirement.

![M3 Swin-T training and MIL convergence](../../results/figures/tv3_training_curves.png)

### 2.3. Per-class AUC on the 13 anomaly classes

| Anomaly class | Swin-T (`cls`) | Swin-T (`mil`) | Difference (MIL − cls) | R(2+1)D K400 (`mil`) |
|---|---:|---:|---:|---:|
| Stealing | 0.9746 | **0.9790** | +0.0044 | 0.9664 |
| Arson | 0.9624 | **0.9666** | +0.0042 | 0.9430 |
| Shooting | 0.9464 | **0.9500** | +0.0036 | 0.8721 |
| Assault | 0.8898 | **0.9276** | +0.0378 | 0.9425 |
| Burglary | 0.9172 | **0.9189** | +0.0017 | 0.9261 |
| Explosion | 0.8783 | **0.9004** | +0.0221 | 0.8469 |
| Abuse | **0.9450** | 0.8853 | −0.0597 | 0.9807 |
| RoadAccidents | **0.8910** | 0.8743 | −0.0167 | 0.8537 |
| Vandalism | 0.8541 | **0.8732** | +0.0190 | 0.9123 |
| Arrest | **0.8814** | 0.8692 | −0.0122 | 0.8333 |
| Shoplifting | 0.6983 | **0.7660** | **+0.0676** | 0.7242 |
| Fighting | 0.6505 | **0.6886** | **+0.0380** | 0.8360 |
| Robbery | 0.5596 | **0.6722** | **+0.1126** | 0.8339 |

*(Swin-T `mil` column: Sultani MLP head with Adagrad.)*
- **Strong classes (> 0.90):** `Stealing` (0.979), `Arson` (0.967), `Shooting` (0.950), `Assault` (0.928), `Burglary` (0.919), `Explosion` (0.900) — events with clear visual changes or abrupt motion.
- **Hard classes improved most by MIL:** `Robbery` (+11.3 points), `Shoplifting` (+6.8), `Fighting` (+3.8). All three remain below the average because at `64×64 @ 3 fps`, concealing goods (Shoplifting) or short scuffles (Robbery/Fighting) are hard to distinguish from normal shopping or walking. The R(2+1)D K400 baseline is notably stronger on Fighting and Robbery.

![Per-class AUC comparison](../../results/figures/tv3_per_class_auc.png)

### 2.4. Ablation experiments (weeks 4–5)
All MIL configurations are **selected on `val_video_auc`** (161 val videos without frame labels); test numbers are reported only and never used to choose models or hyper-parameters.

**(a) Swin-T backbone fine-tuning strategy** (same protocol, same MLP S=32 MIL head):

| Swin-T backbone | Mode | Frame AUC ↑ | FPR@0.5 ↓ | Normal FPR@0.5 ↓ | 14-class acc. |
|---|---|---:|---:|---:|---:|
| Frozen K400 (no fine-tuning) | `mil` | 0.7539 | **0.0995** | **0.0199** | – |
| Full fine-tuning (epoch 4) | `mil` | **0.7885** | 0.1921 | 0.0488 | – |
| Full fine-tuning (epoch 4) | `cls` | 0.7728 | 0.2841 | 0.1084 | **0.586** |
| Partial (stages 3–4) + label smoothing 0.1 (epoch 4) | `cls` | **0.7841** | 0.3450 | 0.1097 | 0.559 |

- **Fine-tuning pays off for Swin-T:** MIL on fine-tuned features beats frozen K400 features by **+3.5 AUC points** (0.754 → 0.789), unlike R(2+1)D-18 whose frozen K400 features already reach 0.783. Swin's K400 features give "softer" scores (fewer false alarms at a 0.5 threshold) but rank frames worse.
- **Partial fine-tuning + label smoothing reduces `cls` overfitting:** test AUC improves by **+1.1 points** (0.773 → 0.784), the peak val clip AUC rises to 0.946 (vs 0.936 with full fine-tuning), and training accuracy grows more slowly (97.7% at epoch 4 vs 98.3%). The FPR at the fixed 0.5 threshold is higher because label smoothing shifts the score distribution up — another reason to calibrate thresholds per model (Section 3).

**(b) MIL head architecture, number of segments, optimiser & regularisation** (fully fine-tuned Swin-T features, 3,000 steps, sorted by val):

| MIL configuration | Head | S | top-k | Optimiser, lr | λ_sparse | Val video AUC ↑ | Test frame AUC | Normal FPR@0.5 |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **mlp_s32_adamw_5e-4** *(selected)* | MLP | 32 | – | AdamW 5e-4 | 8e-5 | **0.9617** | 0.7887 | **0.0384** |
| mlp_s32_adagrad_1e-3 (original Sultani) | MLP | 32 | – | Adagrad 1e-3 | 8e-5 | 0.9611 | 0.7885 | 0.0488 |
| rtfm_s32_k3_adamw_1e-4 | RTFM | 32 | 3 | AdamW 1e-4 | 8e-5 | 0.9610 | **0.7913** | 0.0753 |
| mlp_s32_sparse_high | MLP | 32 | – | Adagrad 1e-3 | 8e-4 | 0.9606 | 0.7885 | 0.0403 |
| rtfm_s32_k3_sparse_high | RTFM | 32 | 3 | AdamW 5e-4 | 8e-4 | 0.9606 | 0.7691 | 0.0591 |
| mlp_s64_adagrad_1e-3 | MLP | 64 | – | Adagrad 1e-3 | 8e-5 | 0.9577 | 0.7885 | 0.0404 |
| rtfm_s64_k6_adamw_5e-4 | RTFM | 64 | 6 | AdamW 5e-4 | 8e-5 | 0.9562 | 0.7703 | 0.0547 |
| rtfm_s32_k3_adamw_5e-4 | RTFM | 32 | 3 | AdamW 5e-4 | 8e-5 | 0.9552 | 0.7619 | 0.0917 |

- **RTFM does not consistently beat the MLP:** the best RTFM configuration (lr 1e-4) has the highest test AUC (0.791) but its val score ties the MLP (0.9610 vs 0.9617), and RTFM is **very sensitive to the learning rate** (0.762–0.791) while the MLP is stable around 0.788–0.789. RTFM also raises more false alarms on Normal videos (normal FPR@0.5 = 5.5–9.2% vs 3.8–4.9%). With 64×64 @ 3 fps features, the temporal context of the dilated convolutions does not compensate for the feature noise.
- **32 vs 64 segments:** no difference for the MLP (0.7885 in both cases), and RTFM gets worse at 64 → keep **S = 32** as in Sultani et al.
- **Optimiser / regularisation:** AdamW 5e-4 gives the highest val score and the lowest normal FPR (3.84%); a 10× larger λ_sparse does not improve AUC.
- **Final MIL model (selected on val):** `swin3d_t_mlp_s32_adamw_5e-4` — test frame AUC **0.7887**, normal FPR@0.5 **3.84%** (`weights/swin3d_t_mil_best.pt`). AUC differences between the MLP configurations (≤ 0.0003) are within noise; the video-level bootstrap significance test belongs to the shared evaluation (TV2).

---

## 3. Alert threshold selection by target FPR (handed over to TV4)

`src/select_threshold.py` calibrates thresholds jointly with the application's post-processing (`moving_average` + `HysteresisAlert` in `app/alerts.py`: `trigger_count=3`, `low_margin=0.1`, `cooldown=5s`) and writes the result to `results/tables/thresholds.json`.

**Leak-free protocol:** for every target normal FPR (1%, 2%, 5%, 10%) and smoothing window (1, 3), the threshold is chosen on the **80 Normal videos of the val set** (~5.7 hours of CCTV), then verified once on the 290 test videos (~6.0 hours of Normal footage, 140 anomalous videos), reporting the frame-level normal FPR, the share of anomalous videos that trigger an alert (with hysteresis) and false alarms per hour.

**Val-selected MIL head `swin3d_t_mlp_s32_adamw_5e-4`, smoothing window 3:**

| Target normal FPR (val) | Threshold τ | Val normal FPR | Val false alarms/h | Test normal FPR | Test frame TPR | Test anomalous videos alerted | Test false alarms/h |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1%** *(recommended)* | **5×10⁻⁶** | 1.0% | 1.06 | **8.5%** | 71.8% | **82.1%** | **3.33** |
| 2% | < 10⁻⁶ | 2.0% | 1.94 | 10.3% | 74.7% | 83.6% | 4.16 |
| 5% | < 10⁻⁶ | 5.0% | 4.59 | 23.3% | 86.0% | 92.1% | 7.32 |
| 10% | < 10⁻⁶ | 10.0% | 6.35 | 35.2% | 93.2% | 96.4% | 11.47 |

*(Without smoothing, the 1% target gives the same test normal FPR of 8.4% with 2.16 false alarms/hour but alerts on 77.9% of anomalous videos.)*

**Findings for deployment:**
- **Saturated scores:** the val-selected MIL head outputs almost binary probabilities (sigmoid ≈ 0 for most normal snippets and ≈ 1 for confident anomalies). Thresholds for every target therefore collapse to values ≤ 5×10⁻⁶, and the calibration does not transfer well: a 1% normal FPR on val becomes **8.5%** on test. The 1% target still meets the project goal of ≤ 5–10% normal FPR, with **~3.3 false alarms per hour** and **82% of anomalous test videos alerted**, so it is the recommended setting for the app (`--app_target 0.01`, the default). Looser targets quickly become unusable (7–11 false alarms/hour).
- **Calibration set size:** only 80 Normal val videos are available, so the calibration is coarse and the val → test gap must be reported as a limitation. Future work: temperature scaling of the MIL logits on val, or calibrating on the logit scale.
- **Per-model thresholds:** the R(2+1)D K400 MIL head (frozen backbone; test-diagnostic analysis only) has a much softer score distribution (τ = 0.07–0.73 for the same targets). **A single hard 0.5 threshold cannot be shared by all models** — the TV4 app should read a per-model calibrated threshold from `results/tables/thresholds.json`.

![Alert threshold trade-off](../../results/figures/tv3_threshold_tradeoff.png)

---

## 4. Explainability (3D Grad-CAM & Swin3D token Grad-CAM)

`src/explain.py` supports both architecture families:
- **3D-CNNs (`r2plus1d_18`, `i3d_r50`, `x3d_s`):** 3D Grad-CAM on the last 3D convolutional layer (`layer4` / `blocks[-2]`).
- **Video Swin-T (`swin3d_t`):** spatio-temporal token Grad-CAM on the final normalisation layer `net.norm` (token grid `8×4×4×768`), with gradients taken w.r.t. the **anomaly log-odds** $\log\sum_{c \ge 1} e^{z_c} - z_0$ (`cls` mode) or the MIL logit (`mil` mode) to avoid gradient saturation when probabilities approach 0 or 1. Per-frame **temporal importance weights** (`temporal_importance`) are also extracted.

### Qualitative example on a real video (`Abuse002_x264.mp4`)
- **`cls` mode (`Abuse002_x264_swin3d_t_cls_explain.png`):** correctly predicts the `Abuse` class with `peak_score = 1.000`.
- **`mil` mode (`Abuse002_x264_swin3d_t_mil_explain.png`, val-selected head):** peak anomaly score `0.998` when the incident happens on the crossing between moving vehicles; the heatmap concentrates on the interaction area on the road, while the low-score contrast segment shows much weaker activation.

![Video Swin-T MIL explanation on Abuse002_x264](../../results/figures/explain/Abuse002_x264_swin3d_t_mil_explain.png)

### Representative correct / incorrect cases on the UCF-Crime test set
Seven test videos were explained with the val-selected MIL head (`results/figures/explain/{TP,FN,FP,TN}_*.png`). Because the scores are saturated (Section 3), the alert threshold line in the figures sits at ≈ 0.
- **True positives:** `Explosion022_x264` (peak 1.000) — the score stays at ≈ 0 for 75 seconds and jumps to 1.0 exactly inside the ground-truth interval (≈ 75–83 s), dropping back once the scene goes dark; the Grad-CAM covers the flash/fire region of the frames at the peak, while the low-score contrast clip at the start of the video shows no activation. `Burglary033_x264` (peak 0.987) behaves the same way.
- **False negatives:** `Abuse030_x264`, `Assault011_x264` (peak 0.000) — short actions far from the camera that become heavily blurred at `64×64 @ 3 fps`; the model never leaves the normal regime.
- **False positives on Normal videos:** `Normal_Videos_884_x264`, `Normal_Videos_725_x264` (peak 1.000) — sudden camera-angle/lighting changes or people moving close to the lens.
- **True negative:** `Normal_Videos_003_x264` (peak 0.000) — the score stays at 0 for the whole video.

![Video Swin-T MIL explanation on Explosion022_x264 (true positive)](../../results/figures/explain/TP_Explosion022_x264_swin3d_t_mil_explain.png)
