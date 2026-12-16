# Detailed task assignment — 4 members (7 weeks)

> Principle: each person = **1 model family** (Deep Learning part) + **1 system area** (Application part).
> Everyone shares `configs/base.yaml`, `src/data`, `src/utils/metrics.py`, `src/evaluate.py` → comparable results.
> Tick `[x]` when done. Each task states its **output** so it can be checked.

| | Model | System area | Main files |
|---|---|---|---|
| **TV1** | M1 R(2+1)D-18 + B0 MobileNetV3-GRU | Data & preprocessing | `scripts/prepare_data.py`, `src/data/*`, `src/models/r2plus1d.py`, `mobilenet_gru.py` |
| **TV2** | M2 I3D-R50 | Evaluation & benchmark | `src/utils/metrics.py`, `src/evaluate.py`, `src/benchmark.py`, `src/visualize.py`, `scripts/run_all_benchmarks.py` |
| **TV3** | M3 Video Swin-T | Training framework & MIL | `src/train.py`, `src/train_mil.py`, `src/extract_features.py`, `src/models/heads.py`, `src/losses/` |
| **TV4** | M4 X3D-S (/MoViNet-A0) | Application & deployment | `app/*`, `src/export_onnx.py`, `Dockerfile` |

---

## Phase 0 — Kick-off (first half of week 1) — WHOLE TEAM
- [ ] Create the GitHub repo from this folder, invite the 4 members; branch convention `feat/<name>-<task>`, merge via Pull Request (1 reviewer)
- [ ] Read PLAN.md, agree on the **experimental protocol** (`configs/base.yaml`) — no changes after week 1
- [ ] Lock the environment: Python 3.10, `pip install -r requirements.txt`; choose where to run GPU jobs (own machine / Colab / Kaggle)
- [ ] Create the wandb project `ucf-crime-vad`, invite the team
- [ ] Meetings: 1 per week (30 minutes) + team chat; TV2 keeps the progress board

---

## TV1 — Data + R(2+1)D-18 + MobileNetV3-GRU

**Week 1 — Data**
- [x] Download Kaggle UCF-Crime into `data/raw/ucf_crime/`; download the temporal label file into `data/annotations/`
- [x] `scripts/prepare_data.py`: group images by video, check missing/broken frames, create train/val (90/10 by video) /test splits → `data/processed/splits/`
- [x] Map test images ↔ frame labels (`src/data/annotations.py`), save `test_frame_labels.npz`; check all 290 test videos match
- [x] `notebooks/01_eda.ipynb`: class distribution, video length, share of anomalous frames, sample frames → **figures for the report**

**Week 2 — Dataloader + baseline**
- [x] `src/data/ucf_crime.py` (16-frame clips, stride 8), `transforms.py` (train/eval), balanced sampler → **handed to the team at the start of week 2**
- [ ] Fine-tune **M1 R(2+1)D-18** in cls mode (with TV3's `train.py`) → `weights/r2plus1d_18_cls.pt`
- [ ] Run `evaluate.py` for M1 → first baseline result

**Weeks 3–4 — Models**
- [ ] Train **B0 MobileNetV3+GRU** in cls mode
- [ ] M1 in MIL mode (feature extraction + `train_mil.py`)
- [ ] Ablation on M1: input 112 vs 160; 8 vs 16-frame clips

**Weeks 5–6 — Analysis**
- [ ] `notebooks/03_error_analysis.ipynb`: per-class AUC, hard classes (Shoplifting, Stealing…), mispredicted examples
- [ ] Plot score over time vs ground truth for 6–8 representative videos
- [ ] Try the best model on 5–10 out-of-dataset videos (public CCTV)

**Week 7 — Report:** sections *Data & preprocessing*, *Models M1/B0*, matching slides

---

## TV2 — Evaluation & benchmark + I3D-R50

**Week 1**
- [ ] Finish `src/utils/metrics.py` (frame AUC, per-class AUC, FPR@0.5, FPR@TPR90) + `tests/test_metrics.py`
- [ ] Download & prepare **RWF-2000** into `data/external/` (cross-dataset)

**Week 2**
- [ ] `src/evaluate.py`: run the 290 test videos, write JSON to `results/tables/`, frame scores to `results/predictions/`
- [ ] `src/benchmark.py`: params, file size, peak VRAM, RAM, latency mean/p95, FPS (batch=1, warm-up)
- [ ] Evaluate TV1's M1 baseline → check the pipeline

**Weeks 3–4 — Models**
- [ ] Fine-tune **M2 I3D-R50** in cls mode; then MIL mode
- [ ] Ablation on M2: frozen vs fine-tuning the last blocks vs full

**Week 5**
- [ ] `scripts/run_all_benchmarks.py`: 5 models × {cls, mil} × {FP32, FP16, ONNX} → `results/tables/summary.csv`
- [ ] `src/visualize.py`: ROC, **AUC-vs-FPS Pareto** (size = VRAM), per-class AUC bars
- [ ] Video-level bootstrap (1000 resamples) → AUC confidence intervals, significance of differences

**Week 6**
- [ ] Cross-dataset evaluation on RWF-2000 (`notebooks/04_cross_dataset.ipynb`)
- [ ] `notebooks/02_results_analysis.ipynb`: final tables & figures

**Week 7 — Report:** sections *Evaluation setup*, *Results & comparison*; merge the summary table; results slides

---

## TV3 — Training framework & MIL + Video Swin-T

**Week 1**
- [x] `src/utils/config.py` (existing), `src/train.py`: AMP training loop, AdamW + cosine, early stopping on val AUC, best checkpoint, wandb logging
- [x] `src/models/heads.py` (ClsHead, MILHead) — checked with every backbone in `src/models/`

**Week 2**
- [x] `src/extract_features.py`: snippet features → `data/features/<model>/`
- [x] `src/data/mil_dataset.py` + `src/train_mil.py` + `src/losses/mil_loss.py`; tested on M1 features (`r2plus1d_18_k400_mil`: frame AUC 0.7831, normal FPR@0.5 = 0.0184)
- [x] Write the train/MIL guide in the README for the team

**Weeks 3–4 — Models**
- [x] Fine-tune **M3 Video Swin-T** in cls mode (`weights/swin3d_t_cls.pt`: frame AUC 0.7728, 834 FPS FP32 on T4)
- [x] M3 in MIL mode (`weights/swin3d_t_mil.pt`: frame AUC 0.7885, normal FPR@0.5 = 0.0488)
- [x] Ablation: add temporal conv/top-k (RTFM-style) to the MIL head on the best model (`results/tables/swin3d_t_mil_ablation.csv`: 8 configurations selected on val → MLP S=32 AdamW 5e-4, test AUC 0.7887; RTFM 0.762–0.791, not consistently better; frozen K400 0.7539 vs full 0.7885)

**Week 5**
- [x] Tune the best model (lr, 32 vs 64 segments, λ_sparse; partial fine-tuning + label smoothing 0.1: Swin `cls` 0.7728 → 0.7841)
- [x] Choose the **alert threshold** for a target FPR → handed to TV4 (`src/select_threshold.py`, `results/tables/thresholds.json`: calibrated on the 80 Normal val videos for the val-selected MIL head; recommended 1% target + smoothing 3 + hysteresis → test normal FPR 8.5%, 82% of anomalous videos alerted, 3.3 false alarms/hour)

**Week 6**
- [x] Explainability: Grad-CAM (3D-CNN) / attention maps (Swin) for correct & incorrect cases (`src/explain.py`, `notebooks/05_explainability.ipynb`, TP/FN/FP/TN figures in `results/figures/explain/`)

**Week 7 — Report:** sections *Method* (fine-tuning, MIL loss), *Model M3*, *Explainability*; method slides (`reports/report/tv3_method_swin_explain.md`, team slide deck in `reports/slides/team_presentation.md`)

---

## TV4 — Application & deployment + X3D-S

**Week 1**
- [x] UI wireframe (video + score chart + event table)
- [x] `app/video_source.py`: read file/webcam/RTSP in a separate thread

**Week 2**
- [x] `app/inference.py`: sliding buffer, sample 1/10 frames, use TV1's **same transform**; tried with M1
- [x] CLI pipeline: video in → CSV of scores over time

**Weeks 3–4 — Model + app v1**
- [x] Fine-tune **M4 X3D-S** in cls mode, then MIL mode (if time: MoViNet-A0)
- [x] `app/streamlit_app.py` v1: video upload, score chart, basic alerts

**Week 5 — Deployment**
- [ ] `src/export_onnx.py`: FP32/FP16 ONNX + INT8 quantisation for M1/M4; check the output error (< 1e-3)
- [ ] `app/alerts.py`: smoothing, hysteresis, save event snapshots/clips, SQLite log, Telegram (optional)
- [ ] App v2: webcam/RTSP, GPU/CPU model selection, threshold control

**Week 6**
- [ ] Measure **alert delay** and **false alarms per hour** on long Normal videos
- [ ] `Dockerfile`, README on running the app; integrate the final model

**Week 7 — Report:** sections *System design & deployment*, *Model M4*; **record the 3–5 minute demo video**; demo slides

---

## Team milestones
| Milestone | Due | Done when |
|---|---|---|
| M0 — Protocol | End of week 1 | Splits + config locked, `pytest` passes |
| M1 — End-to-end baseline | End of week 2 | R(2+1)D has AUC/FPR/FPS on test |
| M2 — All models | End of week 4 | 5 models in cls mode + ≥ 3 models in MIL mode; results table v1 |
| M3 — Deployment model chosen | End of week 5 | Pareto + ONNX benchmark; app v2 running |
| M4 — Code freeze | End of week 6 | Docker runs, cross-dataset done |
| M5 — Submission | Week 7 | Report + slides + code + demo video |

## Deliverables & owners
| Deliverable | Consolidated by | Contributors |
|---|---|---|
| Report (`reports/report/`) | TV2 (merge) | Each member writes their sections |
| Slides (`reports/slides/`) | TV3 | 3–5 slides per member |
| Source code + README | TV4 (final review) | Whole team |
| Demo video (`reports/demo/`) | TV4 | TV1 picks the test videos |
