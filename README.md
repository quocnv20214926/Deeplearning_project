# Violence & Anomaly Detection from Surveillance Cameras (UCF-Crime)
Final project for Introduction to Deep Learning — Track 1 (Application), Topic 7.

- **Plan:** [PLAN.md](PLAN.md) · **Task assignment:** [TASKS.md](TASKS.md)
- **Models:** R(2+1)D-18, I3D-R50, Video Swin-T, X3D-S, MobileNetV3-GRU — each model runs in 2 modes: clip classification (fine-tune) and MIL
- **Metrics:** frame-level ROC-AUC, FPR, FPS, latency, memory footprint

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
pytest tests/
```

## Pipeline
```bash
python scripts/prepare_data.py                                   # TV1
python -m src.train --config configs/m1_r2plus1d.yaml            # fine-tune (cls)
python -m src.extract_features --config configs/m1_r2plus1d.yaml # features for MIL
python -m src.train_mil --config configs/m1_r2plus1d.yaml        # MIL
python -m src.evaluate --config configs/m1_r2plus1d.yaml --mode cls
python -m src.benchmark --config configs/m1_r2plus1d.yaml
python -m src.export_onnx --config configs/m4_x3d.yaml
streamlit run app/streamlit_app.py
```

## Layout
```
configs/   shared + per-model configuration
data/      data (not committed) — see data/README.md
notebooks/ EDA, results analysis, error analysis, Kaggle runs
scripts/   data preparation, batch benchmarks, ablation sweeps
src/       data · models · losses · utils · train · evaluate · benchmark · export · explain
app/       real-time Streamlit app + alerts
weights/   checkpoints (not committed)
results/   tables, figures, logs, predictions
reports/   report, slides, demo video
tests/     unit tests
```

## Train & MIL (TV3) — guide for the whole team
Every command reads `configs/<model>.yaml` (inheriting `base.yaml`). Override without editing files:
`--set train.batch_size=8 train.lr=5e-5`, or the environment variable `CFG_OVERRIDES="key=value;..."` (applies to
**every** script including `evaluate` and `prepare_data` — handy on Kaggle/Colab).

```bash
# 0. quick smoke test (a few videos per class, 1 epoch) before the real run
python -m src.train --config configs/m1_r2plus1d.yaml --limit_videos 2 --epochs 1 --no_wandb
# 1. fine-tune in cls mode -> weights/<model>_cls.pt (best) + <model>_cls_last.pt (resume)
python -m src.train --config configs/m1_r2plus1d.yaml
python -m src.train --config configs/m1_r2plus1d.yaml --resume weights/r2plus1d_18_cls_last.pt   # resume
# 2. extract 16-frame snippet features -> data/features/<model>/{train,val,test}/<video>.npy (existing videos skipped)
python -m src.extract_features --config configs/m1_r2plus1d.yaml --ckpt weights/r2plus1d_18_cls.pt
# 3. train the MIL head -> weights/<model>_mil.pt, scores test from features -> results/tables/<model>_mil.json
python -m src.train_mil --config configs/m1_r2plus1d.yaml
# 3b. MIL ablation (MLP vs RTFM temporal conv + top-k, 32 vs 64 segments; selected on val) & FPR threshold for TV4
python scripts/tune_mil.py --config configs/m3_swin3d.yaml --preset full
python -m src.select_threshold --config configs/m3_swin3d.yaml --ckpt weights/swin3d_t_mil_best.pt --features data/features/swin3d_t
# 3c. explainability (3D Grad-CAM / Swin3D token Grad-CAM)
python -m src.explain --config configs/m3_swin3d.yaml --ckpt weights/swin3d_t_mil_best.pt --mode mil --video Abuse002_x264.mp4
# 4. end-to-end evaluation (TV2) — loads both checkpoint types
python -m src.evaluate --config configs/m1_r2plus1d.yaml --ckpt weights/r2plus1d_18_cls.pt --mode cls
python -m src.evaluate --config configs/m1_r2plus1d.yaml --ckpt weights/r2plus1d_18_mil.pt --mode mil
```

**Validation metric.** The val set is split from Train, so it has **no frame labels**. `train.py` reports `val_clip_auc`
(binary clip-level AUC, score = 1 − softmax[Normal], clip label = video label — used to pick the best epoch, change with
`train.monitor`), `val_video_auc` (top-3 clips) and `val_acc14`. `train_mil.py` and `tune_mil.py` select on
`val_video_auc` (max segment) — never on test. The official reported number is **frame AUC on test** (`evaluate.py`).

**Checkpoints** (`src/utils/model_io.py`): `load_model(cfg, mode, ckpt, device)` returns an end-to-end model taking
Kinetics-normalised clips (B,3,T,H,W); cls → 14-class logits (Normal = class 0), mil → logit of the anomaly score
(`sigmoid` = MIL score; use the default `--mil_output logit` of evaluate). `load_backbone(cfg, ckpt)` for feature extraction.

**Extra config keys** (with defaults): `train.grad_accum` 1 · `train.warmup_epochs` 1 · `train.patience` 5 ·
`train.samples_per_epoch` (= number of train clips, ~40k) · `train.val_max_clips` 16 · `train.label_smoothing` 0 ·
`train.freeze` none|partial|backbone · `model.grad_checkpointing` (Swin) · `mil.iterations` 3000 · `mil.batch_size` 60 ·
`mil.optimizer` adagrad|adamw · `mil.lr` 1e-3 · `mil.head` mlp|rtfm.

**Out of VRAM:** lower `train.batch_size` and raise `train.grad_accum` (keep the product = 16), or set
`model.grad_checkpointing=true` (Swin), or `train.freeze=partial`. Running on Kaggle: [docs/kaggle.md](docs/kaggle.md).

**Backbone notes:** the original I3D/X3D (PyTorchVideo) heads use a fixed AvgPool kernel for 8×224 / 13×160 clips → they
fail on 16×112 clips; replaced with `AdaptiveAvgPool3d` (`src/models/i3d.py`, `x3d.py`). Swin3D K400 weights expect
ImageNet normalisation → converted inside `src/models/swin3d.py`. Tests: `pytest tests/test_tv3_training.py`.
