# Training on Kaggle (TV3 — usable by the whole team)

Notebooks: [`kaggle_tv3_train.ipynb`](../notebooks/kaggle_tv3_train.ipynb) (full TV3 pipeline),
[`kaggle_tv3_finish.ipynb`](../notebooks/kaggle_tv3_finish.ipynb) (ablations, thresholds, explainability in one run),
[`kaggle_tv3_recalibrate.ipynb`](../notebooks/kaggle_tv3_recalibrate.ipynb) (threshold + Grad-CAM for the val-selected MIL head),
[`kaggle_fallback_A.ipynb`](../notebooks/kaggle_fallback_A.ipynb) / [`kaggle_fallback_B.ipynb`](../notebooks/kaggle_fallback_B.ipynb) (train + evaluate M4 + M1 / B0), [`kaggle_final_extras.ipynb`](../notebooks/kaggle_final_extras.ipynb) (RWF-2000 + demo video).

## 1. Create the Kaggle notebook
1. kaggle.com → **Create → New Notebook** → **File → Import Notebook** → pick one of the notebooks above.
2. Right panel (**Session options**):
   - **Accelerator:** `GPU T4 x2` (or `GPU P100`). The code uses one GPU.
   - **Internet:** `On` (to clone the repo, `pip install pytorchvideo`, download the Kinetics weights and the dataset zip).
   - The account must be **phone-verified** to enable GPU and Internet.
3. **Add-ons → Secrets:** add `KAGGLE_API_TOKEN` (Settings → API → Generate New Token on kaggle.com) and tick *Attached*.
   Optional: `WANDB_API_KEY` for Weights & Biases.

## 2. Data: download the zip to local disk
Reading the dataset mounted under `/kaggle/input` is limited to **~100 images/s** even with 64 threads, i.e. ~4 hours for
one pass over the 1.38M images. The notebooks therefore download the original zip (11 GB, ~10 minutes) to `/tmp`
and read images straight from it (`src/data/source.py` supports zip input):
```python
os.environ["CFG_OVERRIDES"] = "data.frames_root=/tmp/ucf/ucf-crime-dataset.zip;train.num_workers=4"
!python scripts/prepare_data.py --steps index --force-index
```
`src/evaluate.py` reads PNG folders, so the notebooks also extract the `Test/` part (111k images, ~1 minute) and pass
`data.frames_root=<extracted folder>` to the evaluation command only.

## 3. Run order (`kaggle_tv3_train.ipynb`)
| Cell | Task | Estimated time |
|---|---|---|
| 0 | clone, install pytorchvideo, set `CFG_OVERRIDES` | 1–2 min |
| 1 | download zip, `prepare_data.py --steps index`, `pytest` | 10–15 min |
| 2 | smoke test: 1 epoch on 2 videos/class (R(2+1)D and Swin) | 2–5 min |
| A | R(2+1)D K400 features + MIL (**week 2**) | 20–30 min |
| B | Swin speed test, then fine-tune M3 Swin-T (**week 3**) | a few hours |
| C | test evaluation, Swin features + MIL, FP32/FP16 benchmark | 30–45 min |
| E | ablation MLP vs RTFM & 32/64 segments (`tune_mil.py`), frozen vs partial | 30–90 min |
| F | val-calibrated threshold (`select_threshold`), Grad-CAM TP/TN/FP/FN | 10–15 min |
| D | plots (`plot_tv3_results.py`) & zip the results | 1 min |

Short cells can run interactively. Long training should run in the background: **Save Version → Save & Run All (Commit)**.
A commit session runs for up to **12 hours** even with the browser closed, and everything in `/kaggle/working/` becomes
the version's **Output**. The GPU quota is ~30 hours/week, so stop interactive sessions when idle.

## 4. Monitoring and troubleshooting
- Per-epoch log: `results/logs/<model>_cls.csv` (loss, `val_clip_auc`, `val_video_auc`, `val_acc14`, minutes/epoch,
  `vram_peak_gb`).
- **CUDA out of memory:** add `--set train.batch_size=4 train.grad_accum=4` (keep the product = 16), or
  `model.grad_checkpointing=true`, or `train.freeze=partial`.
- **Too slow** (see `clip/s` in the log): set `--set train.samples_per_epoch=20000` for shorter epochs and more
  checkpoints.
- **`getcwd` errors after re-running the clone cell:** `cd /kaggle/working` before deleting/re-cloning the repo
  (the notebooks only clone when the folder does not exist).
- **Interrupted / 12-hour limit:** create a new version → **Add Input** → *Your Work → Notebook Output* of the old version
  → copy `weights/<model>_cls*.pt` into `weights/` → run with `--resume weights/<model>_cls_last.pt`.
  Already extracted features are skipped automatically when `data/features/` is copied back.
- **`pytorchvideo` import errors:** only I3D (TV2) and X3D (TV4) need it; Swin and R(2+1)D do not.

## 5. Results to share with the team
- Checkpoints (`weights/*.pt`): keep them in the Output, or create a private Kaggle Dataset that TV2/TV4 can add as input.
- `results/tables/*.json`, `results/logs/*.csv` and `results/predictions/*.npz` → TV2 for the summary table.
- Checkpoints and features are **not committed** to git (see `.gitignore`); only JSON/CSV result tables and figures are.
