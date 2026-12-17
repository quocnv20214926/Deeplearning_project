# Notebooks
| File | Owner | Content |
|---|---|---|
| 01_eda.ipynb | TV1 | Images/videos per class, video length, share of anomalous test frames, sample frames |
| 02_results_analysis.ipynb | TV2 | Summary table, Pareto, ROC, per-class AUC |
| 03_error_analysis.ipynb | TV1 + TV3 | Mispredicted cases, score over time, Grad-CAM |
| 04_cross_dataset.ipynb | TV2 | Evaluation on RWF-2000 |
| 05_explainability.ipynb | TV3 | 3D Grad-CAM / Swin token Grad-CAM figures |
| kaggle_tv3_train.ipynb | TV3 | Kaggle pipeline: train, MIL, ablation, thresholds, explainability |
| kaggle_tv3_finish.ipynb | TV3 | One-shot Kaggle run of the TV3 ablations, thresholds and explainability |
| kaggle_tv3_recalibrate.ipynb | TV3 | Re-calibrate the alert threshold + Grad-CAM with the val-selected MIL head |
| kaggle_fallback_A.ipynb | TV3 | Train + evaluate M4 X3D-S + M1 R(2+1)D-18 on Kaggle (reduced schedule) |
| kaggle_fallback_B.ipynb | TV3 | Train + evaluate B0 MobileNetV2-GRU on Kaggle (reduced schedule) |
| kaggle_final_extras.ipynb | TV3 | RWF-2000 cross-dataset evaluation + demo video |
| 03_error_analysis.ipynb | TV1/TV3 | Per-class AUC, misses / false alarms, score timelines |
