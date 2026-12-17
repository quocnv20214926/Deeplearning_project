"""[Owner: TV1] Error analysis on the 290 test videos (per-class, per-video, score over time).

    python -m src.error_analysis                                   # M1 cls vs M1 MIL vs B0 + per-class table
    python -m src.error_analysis --main r2plus1d_18_cls --compare r2plus1d_18_mil mobilenet_gru_cls

Inputs: results/tables/<tag>.json (src/evaluate.py, src/train_mil.py; DEFAULT_TAGS) for the per-class comparison and
results/predictions/<tag>.npz (per-frame scores) for the per-video analysis of the --main / --compare models.
Outputs (results/tables/error_analysis/, results/figures/error_analysis/):
    per_class_auc.csv / .png   13 anomaly classes x models (AUC on that class's frames + all Normal frames)
    videos_<tag>.csv           one row per test video: detected?, false alarm?, score inside/outside the event
    timelines_<tag>.png        score over time vs ground truth for 8 representative videos (TP / FN / FP / TN)
    hard_classes_<tag>.png     per-class video detection rate and Normal false-alarm rate
A video counts as detected when the max score inside its labelled event >= thr; a Normal video raises a false
alarm when >= `alarm_frames` consecutive frames are >= thr (about 1 s at ~3 fps, like the app's hysteresis).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.constants import CLASSES, NORMAL
from src.evaluate import load_labels
from src.utils import metrics as M

ROOT = Path(__file__).resolve().parents[1]
TABLES, PREDS = ROOT / "results" / "tables", ROOT / "results" / "predictions"
OUT_T, OUT_F = TABLES / "error_analysis", ROOT / "results" / "figures" / "error_analysis"
ANOMALY_CLASSES = [c for c in CLASSES if c != NORMAL]
# one main configuration per model family (the ablation variants stay in their own tables)
# (tags present in results/tables are kept, missing ones are skipped)
DEFAULT_TAGS = ["m1_r2plus1d_cls", "r2plus1d_18_cls", "r2plus1d_18_mil", "r2plus1d_18_k400_mil",
                "b0_mobilenet_gru_cls", "mobilenet_gru_cls", "mobilenet_gru_mil",
                "i3d_r50_frozen_cls", "i3d_r50_full_cls", "i3d_r50_full_mil", "m3_swin3d_cls", "m3_swin3d_partial_cls",
                "swin3d_t_mil", "m4_x3d_cls", "x3d_s_cls", "x3d_s_mil"]


def read_test_split(path=ROOT / "data" / "processed" / "splits" / "test.txt"):
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    return {v: c for v, c, _ in rows}


def load_labels_default():
    return load_labels(ROOT / "data" / "processed" / "splits" / "test_frame_labels.npz")


# --------------------------------------------------------------------------- #
# Per-class AUC across models (from the evaluation JSONs)
# --------------------------------------------------------------------------- #
def per_class_table(tags=tuple(DEFAULT_TAGS), tables_dir=TABLES):
    cols = {}
    for p in sorted(Path(tables_dir).glob("*.json")):
        if tags and p.stem not in tags:
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(d, dict) and isinstance(d.get("per_class_auc"), dict) and "frame_auc" in d:
            cols[p.stem] = {**d["per_class_auc"], "ALL (frame AUC)": d["frame_auc"]}
    df = pd.DataFrame(cols).reindex(ANOMALY_CLASSES + ["ALL (frame AUC)"])
    return df[sorted(df.columns, key=lambda c: -(df.loc["ALL (frame AUC)", c] or 0))] if len(df.columns) else df


def plot_per_class(df, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(df.columns), 6.5))
    im = ax.imshow(df.values.astype(float), cmap="RdYlGn", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(df.columns)), df.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(df.index)), df.index, fontsize=9)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            if v == v:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    ax.axhline(len(df.index) - 1.5, color="k", lw=1)
    fig.colorbar(im, ax=ax, fraction=0.03, label="frame AUC")
    ax.set_title("Per-class frame AUC on UCF-Crime test (class frames + all Normal frames)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Per-video analysis (from the per-frame scores)
# --------------------------------------------------------------------------- #
def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def video_table(scores, labels, video_class, thr=0.5, alarm_frames=3):
    rows = []
    for v in sorted(labels):
        s, y = np.asarray(scores[v], float), labels[v]
        cls = video_class[v]
        inside = s[y == 1] if y.any() else np.array([])
        outside = s[y == 0] if (y == 0).any() else np.array([])
        r = {"video": v, "class": cls, "n_frames": len(y), "anomalous_pct": 100 * y.mean(),
             "max_score": s.max(), "mean_inside": inside.mean() if len(inside) else np.nan,
             "max_inside": inside.max() if len(inside) else np.nan,
             "mean_outside": outside.mean() if len(outside) else np.nan,
             "frames_above_thr_pct": 100 * (s >= thr).mean(),
             "longest_run_above_thr": longest_run(s >= thr)}
        r["video_auc"] = M.frame_auc({v: s}, {v: y}) if 0 < y.mean() < 1 else np.nan
        if cls == NORMAL:
            r["outcome"] = "FP" if r["longest_run_above_thr"] >= alarm_frames else "TN"
        else:
            r["outcome"] = "TP" if r["max_inside"] >= thr else "FN"
            if r["outcome"] == "TP":   # images (~0.33 s each) from the start of the FIRST event to the first alarm in it
                start = int(np.argmax(y))
                end = start + (int(np.argmin(y[start:])) if (y[start:] == 0).any() else len(y) - start)
                hits = np.flatnonzero(s[start:end] >= thr)
                r["delay_frames"] = int(hits[0]) if len(hits) else np.nan   # nan: only a later event was caught
        rows.append(r)
    return pd.DataFrame(rows)


def class_summary(vt):
    g = vt[vt["class"] != NORMAL].groupby("class")
    out = pd.DataFrame({"videos": g.size(), "detected_pct": 100 * g["outcome"].apply(lambda o: (o == "TP").mean()),
                        "mean_inside": g["mean_inside"].mean(), "mean_outside": g["mean_outside"].mean(),
                        "median_anomalous_pct": g["anomalous_pct"].median()})
    n = vt[vt["class"] == NORMAL]
    out.loc[NORMAL] = [len(n), np.nan, np.nan, n["mean_outside"].mean(), 0.0]
    out["false_alarm_pct"] = np.nan
    out.loc[NORMAL, "false_alarm_pct"] = 100 * (n["outcome"] == "FP").mean()
    return out


def pick_examples(vt, n_per=2):
    """Clear TPs (highest in-event margin), FNs (lowest max inside), FPs (most frames above thr), hardest TN."""
    picks = []
    tp = vt[vt.outcome == "TP"].assign(m=lambda d: d.mean_inside - d.mean_outside).sort_values("m", ascending=False)
    picks += list(tp.video[:n_per])
    picks += list(vt[vt.outcome == "FN"].sort_values("max_inside").video[:n_per])
    picks += list(vt[vt.outcome == "FP"].sort_values("frames_above_thr_pct", ascending=False).video[:n_per])
    hard = vt[vt["class"].isin(["Shoplifting", "Stealing", "Robbery", "Fighting"]) & ~vt.video.isin(picks)]
    picks += list(hard.sort_values("video_auc").video[:n_per])
    return picks[:4 * n_per]


def plot_timelines(videos, scores_by_tag, labels, video_class, vt, out, thr=0.5):
    import matplotlib.pyplot as plt
    n = len(videos)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(13, 2.3 * ((n + 1) // 2)), squeeze=False)
    for ax, v in zip(axes.flat, videos):
        y = labels[v]
        t = np.arange(len(y)) / 3.0                      # 1 image = 10 original frames at 30 fps ~ 1/3 s
        ax.fill_between(t, 0, y, step="mid", color="tab:red", alpha=0.18, lw=0, label="ground truth")
        for i, (tag, sc) in enumerate(scores_by_tag.items()):
            ax.plot(t, sc[v], lw=1.2 if i == 0 else 0.9, alpha=1 if i == 0 else 0.75, label=tag)
        ax.axhline(thr, color="gray", ls="--", lw=0.7)
        o = vt.set_index("video").loc[v, "outcome"]
        ax.set_title(f"{v} [{video_class[v]}] - {o}", fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(0, t[-1] if len(t) > 1 else 1)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_hard_classes(cs, out, title):
    import matplotlib.pyplot as plt
    d = cs.drop(index=NORMAL).sort_values("detected_pct")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(d.index, d["detected_pct"], color="tab:blue")
    for i, (p, k) in enumerate(zip(d["detected_pct"], d["videos"])):
        ax.text(p + 1, i, f"{p:.0f}% ({k})", va="center", fontsize=8)
    ax.set_xlim(0, 115)
    ax.set_xlabel("anomalous test videos detected inside the labelled event (%)  (n videos)")
    fa = cs.loc[NORMAL, "false_alarm_pct"]
    ax.set_title(f"{title}: detection per class | Normal videos with a false alarm: {fa:.1f}%", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run(main, compare=(), thr=0.5, alarm_frames=3, preds_dir=PREDS):
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_F.mkdir(parents=True, exist_ok=True)
    labels, video_class = load_labels_default(), read_test_split()
    pc = per_class_table()
    pc.to_csv(OUT_T / "per_class_auc.csv", float_format="%.4f")
    if len(pc.columns):
        plot_per_class(pc, OUT_F / "per_class_auc.png")
    res = {"per_class": pc}
    if not main:
        return res
    scores_by_tag = {}
    for tag in [main, *compare]:
        p = Path(preds_dir) / f"{tag}.npz"
        if p.exists():
            d = np.load(p)
            scores_by_tag[tag] = {k: d[k] for k in d.files}
        else:
            print(f"[skip] no per-frame scores: {p}")
    if main not in scores_by_tag:
        return res
    vt = video_table(scores_by_tag[main], labels, video_class, thr, alarm_frames)
    vt.to_csv(OUT_T / f"videos_{main}.csv", index=False, float_format="%.4f")
    cs = class_summary(vt)
    cs.to_csv(OUT_T / f"classes_{main}.csv", float_format="%.2f")
    picks = pick_examples(vt)
    plot_timelines(picks, scores_by_tag, labels, video_class, vt, OUT_F / f"timelines_{main}.png", thr)
    plot_hard_classes(cs, OUT_F / f"hard_classes_{main}.png", main)
    res.update(videos=vt, classes=cs, picks=picks)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", default="r2plus1d_18_cls", help="tag of results/predictions/<tag>.npz to analyse")
    ap.add_argument("--compare", nargs="*", default=["r2plus1d_18_mil", "mobilenet_gru_cls"])
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--alarm_frames", type=int, default=3)
    args = ap.parse_args()
    res = run(args.main, args.compare, args.thr, args.alarm_frames)
    print(res["per_class"].round(3).to_string())
    if "classes" in res:
        print(res["classes"].round(2).to_string())
        print("timeline videos:", res["picks"])
    print(f"-> {OUT_T}, {OUT_F}")


if __name__ == "__main__":
    main()
