"""[Owner: TV1] Figures for the TV1 report sections & slides, built from existing logs/tables:
1. results/figures/tv1_training_curves.png  — M1 and B0 cls training (train acc, val clip AUC) + MIL convergence
2. results/figures/tv1_ablation.png         — M1 ablation (input size, clip length), if the runs exist

    python scripts/plot_tv1_results.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOGS, TABLES, FIG_DIR = ROOT / "results" / "logs", ROOT / "results" / "tables", ROOT / "results" / "figures"
MODELS = {"r2plus1d_18": "M1 R(2+1)D-18", "mobilenet_gru": "B0 MobileNetV3-GRU"}
ABLATION = [("r2plus1d_18_abl_s112_t16", "112 px, 16 frames"), ("r2plus1d_18_abl_s160_t16", "160 px, 16 frames"),
            ("r2plus1d_18_abl_s112_t8", "112 px, 8 frames")]


def training_curves(out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for i, (tag, name) in enumerate(MODELS.items()):
        p = LOGS / f"{tag}_cls.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        c = f"C{i}"
        axes[0].plot(d.epoch, d.train_acc, "--", color=c, label=f"{name} train acc (14 classes)")
        axes[0].plot(d.epoch, d.val_acc14, "-", color=c, label=f"{name} val video acc")
        axes[1].plot(d.epoch, d.val_clip_auc, "-o", color=c, ms=4, label=name)
        best = d.loc[d.val_clip_auc.idxmax()]
        axes[1].annotate(f"{best.val_clip_auc:.3f}", (best.epoch, best.val_clip_auc), textcoords="offset points",
                         xytext=(0, 6), ha="center", fontsize=8, color=c)
        m = LOGS / f"{tag}_mil.csv"
        if m.exists():
            dm = pd.read_csv(m)
            axes[2].plot(dm["iter"], dm.val_video_auc, color=c, label=name)
    axes[0].set(title="(a) cls fine-tuning: accuracy", xlabel="epoch", ylim=(0, 1.02))
    axes[1].set(title="(b) cls fine-tuning: val clip AUC (selection)", xlabel="epoch")
    axes[1].margins(y=0.15)
    axes[2].set(title="(c) MIL head: val video AUC", xlabel="iteration")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def ablation(out):
    rows = []
    for tag, name in ABLATION:
        p = TABLES / f"{tag}_cls.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            log = LOGS / f"{tag}_cls.csv"
            val = pd.read_csv(log).val_clip_auc.max() if log.exists() else float("nan")
            rows.append((name, d["frame_auc"], d.get("normal_video_fpr@0.5"), val))
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["config", "test frame AUC", "normal-video FPR", "val clip AUC"])
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = range(len(df))
    ax.bar([i - 0.2 for i in x], df["val clip AUC"], 0.4, label="val clip AUC (selection)")
    ax.bar([i + 0.2 for i in x], df["test frame AUC"], 0.4, label="test frame AUC")
    for i, r in df.iterrows():
        ax.text(i + 0.2, r["test frame AUC"] + 0.005, f"{r['test frame AUC']:.3f}", ha="center", fontsize=8)
        ax.text(i - 0.2, r["val clip AUC"] + 0.005, f"{r['val clip AUC']:.3f}", ha="center", fontsize=8)
    ax.set_xticks(list(x), df.config)
    ax.set_ylim(0.6, 1.0)
    ax.set_title("M1 ablation (cls, 4 epochs x 6,000 clips)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return df


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    training_curves(FIG_DIR / "tv1_training_curves.png")
    df = ablation(FIG_DIR / "tv1_ablation.png")
    if df is not None:
        print(df.round(4).to_string(index=False))
    print(f"-> {FIG_DIR}")


if __name__ == "__main__":
    sys.exit(main())
