"""[Owner: TV1/TV3] Error analysis on the UCF-Crime test set from saved per-frame predictions (CPU only).

Inputs: results/predictions/<name>.npz written by src.evaluate / src.train_mil ({video: per-frame scores}) and the test
frame labels. Outputs:
    results/tables/error_analysis_per_class.csv   per-class AUC for every model (+ hardest classes)
    results/tables/error_analysis_videos.csv      per-video detection stats for the reference model (misses / false alarms)
    results/figures/error_analysis_timelines.png  score over time vs ground truth for 8 representative videos

    python scripts/error_analysis.py                                   # every .npz found (reference = first MIL model)
    python scripts/error_analysis.py --names swin3d_t_mil m3_swin3d_cls r2plus1d_18_k400_mil --ref swin3d_t_mil
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.constants import CLASSES, NORMAL  # noqa: E402
from src.utils import metrics as M  # noqa: E402

FPS = 3.0  # 1 in 10 frames of 30 fps video


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return {k: np.asarray(d[k], dtype=float) for k in d.files}


def test_classes():
    out = {}
    for line in (ROOT / "data/processed/splits/test.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            v, c, _ = line.split()
            out[v] = c
    return out


def video_stats(scores, labels, vclass, thr):
    rows = []
    for v, y in labels.items():
        s = scores[v]
        inside, outside = s[y == 1], s[y == 0]
        rows.append({
            "video": v, "class": vclass[v], "n_frames": len(y), "anomalous_frames": int(y.sum()),
            "max_inside_gt": float(inside.max()) if len(inside) else None,
            "max_outside_gt": float(outside.max()) if len(outside) else None,
            "mean_outside_gt": float(outside.mean()) if len(outside) else None,
            "detected": bool(len(inside) and inside.max() >= thr),
            "false_alarm_frames": int((outside >= thr).sum()),
            "video_auc": float(M.roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None,
        })
    return rows


def pick_videos(stats, vclass, k=8):
    """2 best detections, 3 worst misses (anomalous videos), 2 worst false alarms + 1 quiet Normal video."""
    anom = [r for r in stats if r["anomalous_frames"] > 0]
    normal = [r for r in stats if vclass[r["video"]] == NORMAL]
    best = sorted(anom, key=lambda r: -(r["video_auc"] or 0))[:2]
    worst = sorted(anom, key=lambda r: (r["max_inside_gt"] or 0) - (r["max_outside_gt"] or 0))[:3]
    fa = sorted(normal, key=lambda r: -r["false_alarm_frames"])[:2]
    quiet = sorted(normal, key=lambda r: r["max_outside_gt"] or 0)[:1]
    picked, seen = [], set()
    for tag, group in [("best", best), ("miss", worst), ("false alarm", fa), ("quiet normal", quiet)]:
        for r in group:
            if r["video"] not in seen:
                picked.append((tag, r["video"]))
                seen.add(r["video"])
    return picked[:k]


def plot_timelines(picked, preds, labels, vclass, ref, thr, out):
    fig, axes = plt.subplots(len(picked), 1, figsize=(12, 2.0 * len(picked)), squeeze=False)
    colors = plt.cm.tab10.colors
    for ax, (tag, v) in zip(axes[:, 0], picked):
        y = labels[v]
        t = np.arange(len(y)) / FPS
        on = np.flatnonzero(np.diff(np.r_[0, y, 0]))
        for a, b in zip(on[::2], on[1::2]):
            ax.axvspan(a / FPS, b / FPS, color="#d62728", alpha=0.15, lw=0)
        for i, (name, scores) in enumerate(preds.items()):
            ax.plot(t, scores[v], lw=1.6 if name == ref else 1.0, color=colors[i % 10], label=name,
                    alpha=1.0 if name == ref else 0.75)
        ax.axhline(thr, color="k", ls="--", lw=0.8)
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("score", fontsize=8)
        ax.set_title(f"{v} ({vclass[v]}) — {tag}", fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[0, 0].legend(fontsize=7, loc="upper right", ncol=2, framealpha=0.9)
    fig.suptitle("Anomaly score over time vs ground truth (red band = annotated anomaly, dashed = threshold)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", nargs="*", help="prediction files (without .npz) in results/predictions")
    ap.add_argument("--ref", help="reference model for the per-video table and video selection")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    pred_dir = ROOT / "results/predictions"
    names = args.names or sorted(p.stem for p in pred_dir.glob("*.npz") if "rwf" not in p.stem)
    labels = {k: v.astype(int) for k, v in load_npz(ROOT / "data/processed/splits/test_frame_labels.npz").items()}
    vclass = test_classes()
    preds = {}
    for n in names:
        p = load_npz(pred_dir / f"{n}.npz")
        if set(p) >= set(labels) and all(len(p[v]) == len(labels[v]) for v in labels):
            preds[n] = p
        else:
            print(f"skipping {n}: videos or lengths do not match the test labels")
    if not preds:
        raise SystemExit("No usable prediction files in results/predictions")
    ref = args.ref or next((n for n in preds if n.endswith("_mil")), next(iter(preds)))

    tables, figures = ROOT / "results/tables", ROOT / "results/figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    per_class = {n: M.per_class_auc(s, labels, vclass, NORMAL) for n, s in preds.items()}
    classes = [c for c in CLASSES if c != NORMAL]
    with open(tables / "error_analysis_per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class"] + list(preds) + ["mean"])
        for c in classes:
            vals = [per_class[n].get(c) for n in preds]
            ok = [v for v in vals if v is not None]
            w.writerow([c] + [f"{v:.4f}" if v is not None else "" for v in vals] + [f"{np.mean(ok):.4f}" if ok else ""])
    mean_auc = {c: np.mean([per_class[n][c] for n in preds if per_class[n].get(c) is not None]) for c in classes}
    hardest = sorted(mean_auc, key=mean_auc.get)[:4]
    print("Hardest classes (mean AUC over models):", ", ".join(f"{c} {mean_auc[c]:.3f}" for c in hardest))

    stats = video_stats(preds[ref], labels, vclass, args.threshold)
    with open(tables / "error_analysis_videos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(sorted(stats, key=lambda r: (r["class"], r["video"])))
    anom = [r for r in stats if r["anomalous_frames"] > 0]
    normal = [r for r in stats if vclass[r["video"]] == NORMAL]
    print(f"[{ref} @ {args.threshold}] detected {sum(r['detected'] for r in anom)}/{len(anom)} anomalous videos; "
          f"{sum(r['false_alarm_frames'] > 0 for r in normal)}/{len(normal)} Normal videos have >= 1 false-alarm frame")

    picked = pick_videos(stats, vclass)
    plot_timelines(picked, preds, labels, vclass, ref, args.threshold, figures / "error_analysis_timelines.png")
    print("Saved -> results/tables/error_analysis_per_class.csv, error_analysis_videos.csv, "
          "results/figures/error_analysis_timelines.png")


if __name__ == "__main__":
    main()
