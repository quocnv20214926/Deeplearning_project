"""Final report/slide figures built only from results/tables/*.json (no GPU, no torch needed).

    python scripts/make_report_figures.py

Writes results/figures/final_*.png and results/tables/final_summary.csv.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

T = Path("results/tables")
F = Path("results/figures")
F.mkdir(parents=True, exist_ok=True)

NAVY, TEAL, ORANGE, GREY, RED = "#1f2a44", "#1d8a99", "#e0872b", "#8a93a3", "#c0392b"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#444", "axes.titleweight": "bold",
    "axes.titlesize": 13, "figure.dpi": 200, "savefig.bbox": "tight",
})

# model -> (cls json, mil json, bench json, thresholds json)
MODELS = {
    "R(2+1)D-18": ("m1_r2plus1d_cls", "r2plus1d_18_mil", "m1_r2plus1d_cls_fp32_bench", "r2plus1d_18_mil_thresholds"),
    "I3D-R50": ("i3d_r50_frozen_cls", "i3d_r50_full_mil", "i3d_r50_frozen_cls_fp32_bench", "i3d_r50_mil_thresholds"),
    "Video Swin-T": ("m3_swin3d_partial_cls", "swin3d_t_mil", "m3_swin3d_cls_fp32_bench", "swin3d_t_mil_thresholds"),
    "X3D-S": ("m4_x3d_cls", "x3d_s_mil", "m4_x3d_cls_fp32_bench", "x3d_s_mil_thresholds"),
    "MobileNetV3-GRU": ("b0_mobilenet_gru_cls", "mobilenet_gru_mil", "b0_mobilenet_gru_cls_fp32_bench",
                        "mobilenet_gru_mil_thresholds"),
}


def J(name):
    return json.loads((T / f"{name}.json").read_text(encoding="utf-8"))


rows = []
for label, (cls, mil, bench, thr) in MODELS.items():
    c, m, b, t = J(cls), J(mil), J(bench), J(thr)
    rec = t["recommended_for_app"]
    row = [x for x in t["table"] if x["smooth_window"] == rec["smooth_window"]
           and abs(x["target_normal_fpr"] - rec["target_normal_fpr"]) < 1e-9][0]["test"]
    rows.append(dict(
        model=label, cls_auc=c["frame_auc"], mil_auc=m["frame_auc"], acc14=c.get("acc_14cls"),
        params_m=b["params_m"], file_mb=b["file_mb"], vram_mb=b["vram_peak_mb"],
        latency_ms=b["latency_ms_mean"], fps=b["fps"], tau=rec["threshold"],
        normal_fpr=row["normal_video_fpr"], video_tpr=row["video_tpr"],
        hyst_tpr=row["hysteresis_video_tpr"], fa_per_h=row["false_alerts_per_hour"],
        per_class=m["per_class_auc"]))

with open(T / "final_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    keys = [k for k in rows[0] if k != "per_class"]
    w.writerow(keys)
    for r in rows:
        w.writerow([r[k] for k in keys])

# 1) cls vs MIL frame AUC
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = np.arange(len(rows))
wd = 0.38
b1 = ax.bar(x - wd / 2, [r["cls_auc"] for r in rows], wd, color=GREY, label="Clip classification (14 classes)")
b2 = ax.bar(x + wd / 2, [r["mil_auc"] for r in rows], wd, color=TEAL, label="Weakly-supervised MIL")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.004, f"{r.get_height():.3f}",
                ha="center", va="bottom", fontsize=8.5)
ax.axhline(0.75, color=ORANGE, ls="--", lw=1)
ax.text(-0.48, 0.744, "project target 0.75", color=ORANGE, ha="left", va="top", fontsize=8.5)
ax.set_xticks(x, [r["model"] for r in rows], fontsize=9.5)
ax.set_ylim(0.70, 0.86)
ax.set_ylabel("Frame-level ROC-AUC (test)")
ax.set_title("Frame-level AUC on the UCF-Crime test set")
ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
fig.savefig(F / "final_auc_cls_vs_mil.png")
plt.close(fig)

# 2) accuracy vs speed
fig, ax = plt.subplots(figsize=(7.2, 4.0))
cols = [NAVY, GREY, ORANGE, TEAL, RED]
for r, c in zip(rows, cols):
    ax.scatter(r["latency_ms"], r["mil_auc"], s=60 + 22 * r["params_m"], color=c, alpha=.85, edgecolor="white", lw=1.2)
    ax.annotate(f'{r["model"]}\n{r["params_m"]:.1f}M params', (r["latency_ms"], r["mil_auc"]),
                textcoords="offset points", xytext=(10, 6), fontsize=8.5)
ax.set_xscale("log")
ax.set_xlabel("Latency per 16-frame clip (ms, Tesla T4, FP32, batch 1, log scale)")
ax.set_ylabel("Frame AUC (MIL, test)")
ax.set_ylim(0.74, 0.83)
ax.set_xlim(4, 120)
ax.set_title("Accuracy versus inference cost")
fig.savefig(F / "final_accuracy_vs_latency.png")
plt.close(fig)

# 3) per-class AUC heat map (MIL)
classes = sorted(rows[0]["per_class"])
mat = np.array([[r["per_class"][c] for r in rows] for c in classes])
order = np.argsort(-mat.mean(axis=1))
names = [r["model"].replace("MobileNetV3-GRU", "MobileNet\nGRU").replace("Video Swin-T", "Video\nSwin-T")
         .replace("R(2+1)D-18", "R(2+1)D\n-18") for r in rows]
fig, ax = plt.subplots(figsize=(6.6, 5.0))
im = ax.imshow(mat[order], cmap="YlGnBu", vmin=0.5, vmax=1.0, aspect="auto")
ax.set_xticks(range(len(rows)), names, fontsize=8.5)
ax.set_yticks(range(len(classes)), [classes[i] for i in order], fontsize=9)
for i, ci in enumerate(order):
    for j in range(len(rows)):
        v = mat[ci, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.82 else "#222")
ax.set_title("Per-class AUC (MIL, test)")
for s in ax.spines.values():
    s.set_visible(False)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
fig.savefig(F / "final_per_class_auc.png")
plt.close(fig)

# 4) operating point at the recommended app threshold
fig, ax = plt.subplots(figsize=(7.2, 4.0))
for r, c in zip(rows, cols):
    ax.scatter(r["fa_per_h"], r["hyst_tpr"] * 100, s=130, color=c, edgecolor="white", lw=1.2, zorder=3)
    ax.annotate(f'{r["model"]}{"*" if r["model"] == "I3D-R50" else ""}  (tau={r["tau"]:.2f})', (r["fa_per_h"], r["hyst_tpr"] * 100),
                textcoords="offset points", xytext=(9, -3), fontsize=8.5)
ax.set_xlabel("False alerts per hour of normal footage (test, 6.0 h)")
ax.set_ylabel("Anomalous test videos alerted (%)")
ax.set_xlim(0, 9.5)
ax.set_ylim(35, 85)
ax.grid(alpha=.25)
ax.set_title("Operating point of the deployed alert rule")
ax.text(0.99, 0.02, "* frozen-backbone I3D re-run used by the app (test AUC 0.736 MIL)", transform=ax.transAxes, ha="right", fontsize=8, color="#555")
fig.savefig(F / "final_operating_points.png")
plt.close(fig)
print("wrote", sorted(p.name for p in F.glob("final_*.png")))
for r in rows:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "per_class"})
