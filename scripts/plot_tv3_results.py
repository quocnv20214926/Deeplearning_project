"""[Owner: TV3] Build the TV3 analysis figures for the report & slides from existing logs/tables/predictions:
1. results/figures/tv3_training_curves.png    — Swin-T cls training + MIL convergence (Swin-T vs R(2+1)D K400)
2. results/figures/tv3_per_class_auc.png      — AUC on the 13 anomaly classes (Swin cls vs Swin MIL vs R(2+1)D K400 MIL)
3. results/figures/tv3_threshold_tradeoff.png — Threshold trade-off (Normal FPR, frame TPR, false alarms/hour)

    python scripts/plot_tv3_results.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_training_curves():
    cls_rows = read_csv(ROOT / "results/logs/swin3d_t_cls.csv")
    swin_mil = read_csv(ROOT / "results/logs/swin3d_t_mil.csv")
    r21d_mil = read_csv(ROOT / "results/logs/r2plus1d_18_k400_mil.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=160)

    # Panel 1: Swin-T cls loss & accuracy
    ep = [int(r["epoch"]) for r in cls_rows]
    tr_loss = [float(r["train_loss"]) for r in cls_rows]
    tr_acc = [float(r["train_acc"]) for r in cls_rows]
    va_acc = [float(r["val_acc14"]) for r in cls_rows]
    ax = axes[0]
    ax.plot(ep, tr_loss, "o-", color="#d62728", lw=2, label="Train loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss", color="#d62728")
    ax.tick_params(axis="y", labelcolor="#d62728")
    ax.set_title("M3 Swin-T (cls): Loss & Overfitting", fontweight="bold")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(ep, tr_acc, "s--", color="#1f77b4", lw=1.8, label="Train clip acc14")
    ax2.plot(ep, va_acc, "^-", color="#2ca02c", lw=2.0, label="Val video acc14")
    ax2.set_ylabel("Accuracy (14 classes)", color="#1f77b4")
    ax2.set_ylim(0.45, 1.05)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)

    # Panel 2: Swin-T cls Val AUC
    va_clip_auc = [float(r["val_clip_auc"]) for r in cls_rows]
    va_vid_auc = [float(r["val_video_auc"]) for r in cls_rows]
    best_ep = ep[int(np.argmax(va_clip_auc))]
    ax = axes[1]
    ax.plot(ep, va_clip_auc, "o-", color="#1f77b4", lw=2, label="Val clip AUC (monitor)")
    ax.plot(ep, va_vid_auc, "s-", color="#ff7f0e", lw=2, label="Val video AUC (top-3)")
    ax.axvline(best_ep, color="#2ca02c", ls="--", lw=1.4, label=f"Best epoch = {best_ep}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ROC-AUC (val set)")
    ax.set_title("M3 Swin-T (cls): Val AUC & Early Stopping", fontweight="bold")
    ax.set_ylim(0.87, 0.97)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 3: MIL convergence (Swin-T fine-tuned vs R(2+1)D K400)
    it_s = [int(r["iter"]) for r in swin_mil]
    auc_s = [float(r["val_video_auc"]) for r in swin_mil]
    it_r = [int(r["iter"]) for r in r21d_mil]
    auc_r = [float(r["val_video_auc"]) for r in r21d_mil]
    ax = axes[2]
    ax.plot(it_s, auc_s, "o-", ms=3, lw=2, color="#1f77b4", label="Swin-T (fine-tuned) MIL")
    ax.plot(it_r, auc_r, "s-", ms=3, lw=2, color="#9467bd", label="R(2+1)D-18 (K400) MIL")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Val Video AUC")
    ax.set_title("MIL head convergence (32 segments)", fontweight="bold")
    ax.set_ylim(0.84, 0.98)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    out = FIG_DIR / "tv3_training_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def plot_per_class_auc():
    m_cls = json.loads((ROOT / "results/tables/m3_swin3d_cls.json").read_text(encoding="utf-8"))
    m_mil = json.loads((ROOT / "results/tables/swin3d_t_mil.json").read_text(encoding="utf-8"))
    m_r21 = json.loads((ROOT / "results/tables/r2plus1d_18_k400_mil.json").read_text(encoding="utf-8"))

    classes = sorted(m_mil["per_class_auc"].keys(), key=lambda c: m_mil["per_class_auc"][c])
    x = np.arange(len(classes))
    w = 0.27

    v_cls = [m_cls["per_class_auc"][c] for c in classes]
    v_mil = [m_mil["per_class_auc"][c] for c in classes]
    v_r21 = [m_r21["per_class_auc"][c] for c in classes]

    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=160)
    ax.bar(x - w, v_cls, w, color="#ff7f0e", alpha=0.88,
           label=f"M3 Swin-T (cls) — Frame AUC {m_cls['frame_auc']:.4f}")
    ax.bar(x, v_mil, w, color="#1f77b4", alpha=0.92,
           label=f"M3 Swin-T (MIL) — Frame AUC {m_mil['frame_auc']:.4f}")
    ax.bar(x + w, v_r21, w, color="#9467bd", alpha=0.85,
           label=f"M1 R(2+1)D K400 (MIL) — Frame AUC {m_r21['frame_auc']:.4f}")

    ax.axhline(0.80, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=32, ha="right", fontsize=9.5)
    ax.set_ylim(0.45, 1.03)
    ax.set_ylabel("Frame-level ROC-AUC (UCF-Crime test set)")
    ax.set_title("Per-class AUC on the 13 anomaly classes: M3 Video Swin-T (cls vs MIL) & R(2+1)D K400 MIL baseline",
                 fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9.5)

    fig.tight_layout()
    out = FIG_DIR / "tv3_per_class_auc.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def plot_threshold_tradeoff():
    thr_path = ROOT / "results/tables/thresholds.json"
    if not thr_path.exists():
        print("Skipping tv3_threshold_tradeoff.png: results/tables/thresholds.json not found")
        return
    data = json.loads(thr_path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)

    colors = {"swin3d_t_mil": "#1f77b4", "r2plus1d_18_k400_mil": "#9467bd"}
    labels = {"swin3d_t_mil": "M3 Swin-T MIL", "r2plus1d_18_k400_mil": "M1 R(2+1)D K400 MIL"}

    for tag, report in data.items():
        rows = [r for r in report["table"] if r["smooth_window"] == 3]
        if not rows:
            continue
        fprs = [r["target_normal_fpr"] * 100 for r in rows]
        tprs = [r.get("test", r["calibration"]).get("frame_tpr", 0) * 100 for r in rows]
        faph = [r.get("test", r["calibration"])["false_alerts_per_hour"] for r in rows]
        thrs = [r["threshold"] for r in rows]
        c = colors.get(tag, "#2ca02c")
        split = report.get("calibration_split", "val")
        lb = labels.get(tag, tag) + (" (val-calibrated)" if split == "val" else " (test diagnostic)")

        axes[0].plot(fprs, tprs, "o-", lw=2.2, color=c, label=lb)
        for xf, yt, th in zip(fprs, tprs, thrs):
            axes[0].annotate(f"τ={th:.2f}" if th >= 0.01 else f"τ={th:.0e}", (xf, yt), textcoords="offset points", xytext=(4, 5), fontsize=8, color=c)

        axes[1].plot(fprs, faph, "s-", lw=2.2, color=c, label=lb)
        for xf, ya, th in zip(fprs, faph, thrs):
            axes[1].annotate(f"{ya:.1f}/h", (xf, ya), textcoords="offset points", xytext=(4, 5), fontsize=8, color=c)

    axes[0].set_xlabel("Target normal-video FPR on the calibration set (%)")
    axes[0].set_ylabel("Frame-level TPR on test (%)")
    axes[0].set_title("Sensitivity (TPR) vs target normal FPR (smooth=3)", fontweight="bold")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_xlabel("Target normal-video FPR on the calibration set (%)")
    axes[1].set_ylabel("False alarms / hour (with hysteresis)")
    axes[1].set_title("False alarms per hour on normal CCTV (matches TV4 app)", fontweight="bold")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out = FIG_DIR / "tv3_threshold_tradeoff.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    plot_training_curves()
    plot_per_class_auc()
    plot_threshold_tradeoff()
