"""[Owner: TV4/TV3] Render a demo video of the alert pipeline (same components as the Streamlit app).

For each input video: app.inference.SlidingWindowInference scores 16-frame snippets (1/10 frame sampling, the training
preprocessing), app.alerts.HysteresisAlert turns smoothed scores into alerts, and the original frames are rendered with
a live score chart, the alert threshold and an ALERT banner. Videos are concatenated with title cards.

    python scripts/make_demo_video.py --config configs/m3_swin3d.yaml --ckpt weights/swin3d_t_mil.pt --mode mil \\
        --videos Abuse002_x264.mp4 path/to/fight.avi path/to/normal.avi --out reports/demo/demo.mp4

The threshold defaults to the model's `recommended_for_app` entry in results/tables/thresholds.json (else 0.5).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.alerts import HysteresisAlert  # noqa: E402
from app.inference import SlidingWindowInference, iter_video_scores  # noqa: E402
from src.utils.config import load_config  # noqa: E402

W, H, PANEL = 960, 540, 200


def recommended(tag):
    path = ROOT / "results/tables/thresholds.json"
    if path.exists():
        rec = (json.loads(path.read_text(encoding="utf-8")).get(tag) or {}).get("recommended_for_app") or {}
        if "threshold" in rec:
            return float(rec["threshold"]), int(rec.get("smooth_window", 3))
    return 0.5, 3


def title_card(text, sub, fps, seconds=1.5):
    img = np.full((H + PANEL, W, 3), 25, np.uint8)
    cv2.putText(img, text, (40, (H + PANEL) // 2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (40, (H + PANEL) // 2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1, cv2.LINE_AA)
    return [img] * int(fps * seconds)


def draw_panel(times, scores, alerts, t_now, duration, thr):
    panel = np.full((PANEL, W, 3), 245, np.uint8)
    x0, x1, y0, y1 = 60, W - 20, 20, PANEL - 35
    cv2.rectangle(panel, (x0, y0), (x1, y1), (200, 200, 200), 1)
    to_x = lambda t: int(x0 + (x1 - x0) * min(t / max(duration, 1e-6), 1.0))  # noqa: E731
    to_y = lambda s: int(y1 - (y1 - y0) * float(np.clip(s, 0, 1)))  # noqa: E731
    for t, a in zip(times, alerts):  # shade snippets with an active alert
        if a and t <= t_now:
            cv2.line(panel, (to_x(t), y0), (to_x(t), y1), (210, 210, 255), 3)
    cv2.line(panel, (x0, to_y(thr)), (x1, to_y(thr)), (40, 40, 220), 1, cv2.LINE_AA)
    cv2.putText(panel, f"threshold {thr:.3g}", (x1 - 170, to_y(thr) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 220), 1)
    pts = [(to_x(t), to_y(s)) for t, s in zip(times, scores) if t <= t_now]
    if len(pts) > 1:
        cv2.polylines(panel, [np.array(pts, np.int32)], False, (180, 100, 30), 2, cv2.LINE_AA)
    cv2.line(panel, (to_x(t_now), y0), (to_x(t_now), y1), (90, 90, 90), 1)
    cv2.putText(panel, "anomaly score", (5, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1)
    cv2.putText(panel, f"t = {t_now:5.1f} s", (x0, PANEL - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1)
    return panel


def render_video(path, inference, thr, writer_fps, out_frames, model_label):
    rows = list(iter_video_scores(path, inference))
    alert = HysteresisAlert(thr)
    times, scores, alerts = [], [], []
    for r in rows:
        alert.update(min(max(float(r["score"]), 0.0), 1.0), float(r["timestamp_seconds"]))
        times.append(float(r["timestamp_seconds"]))
        scores.append(float(r["score"]))
        alerts.append(alert.active)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    duration = n / fps
    step = max(1, round(fps / writer_fps))
    out_frames += title_card(Path(path).name, f"{model_label} | threshold {thr:.3g} | smoothing + hysteresis", writer_fps)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            t = i / fps
            k = int(np.searchsorted(times, t, side="right")) - 1
            frame = cv2.resize(frame, (W, H))
            if k >= 0:
                active = alerts[k]
                color = (40, 40, 220) if active else (60, 160, 60)
                label = "ALERT: anomaly detected" if active else "normal"
                cv2.rectangle(frame, (0, 0), (W, 44), color, -1)
                cv2.putText(frame, f"{label}   score {scores[k]:.2f}", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                            (255, 255, 255), 2, cv2.LINE_AA)
            out_frames.append(np.vstack([frame, draw_panel(times, scores, alerts, t, duration, thr)]))
        i += 1
    cap.release()
    return {"video": Path(path).name, "snippets": len(rows), "max_score": max(scores) if scores else None,
            "alert_seconds": float(sum(1 for a in alerts if a) * inference.stride * inference.frame_step / fps)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["cls", "mil"], default="mil")
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", default="reports/demo/demo.mp4")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--fps", type=float, default=15.0, help="output frame rate")
    ap.add_argument("--device")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tag = re.sub(r"_(cls|mil)$", "", Path(args.ckpt).stem) + f"_{args.mode}"
    thr, sw = recommended(tag)
    thr = args.threshold if args.threshold is not None else thr
    first = SlidingWindowInference(cfg, args.ckpt, mode=args.mode, device=args.device, smooth_window=sw)
    frames, summary = [], []
    for v in args.videos:  # fresh buffers per video, model loaded once
        inference = SlidingWindowInference(cfg, args.ckpt, mode=args.mode, device=args.device, smooth_window=sw,
                                           model=first.model)
        summary.append(render_video(v, inference, thr, args.fps, frames, f"{cfg['model']['name']} ({args.mode})"))
        print(summary[-1], flush=True)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H + PANEL))
    for f in frames:
        writer.write(f)
    writer.release()
    (out.with_suffix(".json")).write_text(json.dumps({"threshold": thr, "videos": summary}, indent=2), encoding="utf-8")
    print(f"Saved demo -> {out} ({len(frames) / args.fps:.0f} s)")


if __name__ == "__main__":
    main()
