"""[Owner: TV2/TV3] Cross-dataset evaluation on RWF-2000 (video-level labels only: Fight=1, NonFight=0).

Prerequisite: frames prepared with scripts/prepare_rwf2000.py (1/10 frames, 64x64, Kaggle layout):
    python scripts/prepare_rwf2000.py --src <RWF-2000 folder> --dst data/external/rwf2000

    python scripts/eval_cross_dataset.py --config configs/m3_swin3d.yaml --ckpt weights/swin3d_t_mil.pt --mode mil
    python scripts/eval_cross_dataset.py --config configs/m3_swin3d.yaml --ckpt weights/swin3d_t_cls.pt --mode cls

Each clip is scored with non-overlapping 16-frame snippets (same preprocessing as UCF-Crime test); the video score is the
max (and top-3 mean) of its snippet scores. Reports video-level ROC-AUC, accuracy at the model's recommended alert threshold
(results/tables/thresholds.json, if present) and at 0.5, and writes
results/tables/<tag>_<mode>_rwf2000.json + results/predictions/<tag>_<mode>_rwf2000.csv.
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.transforms import build_eval_transform  # noqa: E402
from src.data.ucf_crime import clip_starts  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.model_io import load_model  # noqa: E402

_FRAME = re.compile(r"^(?P<video>.+)_(?P<idx>\d+)\.png$")


def list_frames(frames_root):
    """{video: [png paths sorted by original frame index]} from <frames_root>/Test/<class>/<video>_<idx>.png."""
    groups = defaultdict(list)
    for p in Path(frames_root).glob("Test/*/*.png"):
        m = _FRAME.match(p.name)
        if m:
            groups[m["video"]].append((int(m["idx"]), p))
    return {v: [p for _, p in sorted(items)] for v, items in groups.items()}


def recommended_threshold(tag_candidates, default=0.5):
    path = ROOT / "results/tables/thresholds.json"
    if not path.exists():
        return default, None
    table = json.loads(path.read_text(encoding="utf-8"))
    for tag in tag_candidates:
        rec = (table.get(tag) or {}).get("recommended_for_app")
        if rec and "threshold" in rec:
            return float(rec["threshold"]), tag
    return default, None


@torch.no_grad()
def score_video(model, paths, transform, clip_len, mode, device, batch_size=32):
    frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    n = len(frames)
    starts = clip_starts(n, clip_len, clip_len)
    scores = []
    for i in range(0, len(starts), batch_size):
        clips = []
        for s in starts[i:i + batch_size]:
            idx = np.clip(np.arange(s, s + clip_len), 0, n - 1)
            clips.append(transform(frames[idx]))
        x = torch.stack(clips).to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            out = model(x).float()
        s = 1.0 - out.softmax(-1)[:, 0] if mode == "cls" else out.reshape(len(clips), -1)[:, 0].sigmoid()
        scores.append(s.cpu().numpy())
    return np.concatenate(scores)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["cls", "mil"], required=True)
    ap.add_argument("--data", default="data/external/rwf2000", help="output folder of prepare_rwf2000.py")
    ap.add_argument("--tag", help="default: checkpoint file stem without _cls/_mil")
    ap.add_argument("--device")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)
    rows = list(csv.DictReader(open(data / "test_list.csv", encoding="utf-8")))
    frames = list_frames(data / "frames")
    tag = args.tag or re.sub(r"_(cls|mil)$", "", Path(args.ckpt).stem)
    model = load_model(cfg, args.mode, args.ckpt, device)
    transform = build_eval_transform(cfg)
    clip_len = cfg["data"]["clip_len"]

    out_rows, y, s_max, s_top3 = [], [], [], []
    for i, r in enumerate(rows, 1):
        paths = frames.get(r["video"])
        if not paths:
            print(f"skipping {r['video']}: no frames")
            continue
        sc = score_video(model, paths, transform, clip_len, args.mode, device, args.batch_size)
        top = np.sort(sc)[-min(3, len(sc)):]
        y.append(int(r["label"]))
        s_max.append(float(sc.max()))
        s_top3.append(float(top.mean()))
        out_rows.append({"video": r["video"], "label": r["label"], "n_snippets": len(sc),
                         "score_max": s_max[-1], "score_top3": s_top3[-1]})
        if i % 50 == 0:
            print(f"  {i}/{len(rows)} clips", flush=True)

    y, s_max, s_top3 = np.array(y), np.array(s_max), np.array(s_top3)
    thr, thr_tag = recommended_threshold([f"{tag}_{args.mode}", f"{tag}_mil", tag])
    res = {
        "dataset": "RWF-2000", "model": tag, "mode": args.mode, "ckpt": str(args.ckpt),
        "n_videos": int(len(y)), "n_fight": int(y.sum()),
        "video_auc_max": float(roc_auc_score(y, s_max)),
        "video_auc_top3": float(roc_auc_score(y, s_top3)),
        "acc@0.5": float(((s_max >= 0.5) == y).mean()),
        "recommended_threshold": thr, "threshold_source": thr_tag,
        "acc@recommended": float(((s_max >= thr) == y).mean()),
        "tpr@recommended": float((s_max[y == 1] >= thr).mean()),
        "fpr@recommended": float((s_max[y == 0] >= thr).mean()),
    }
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/predictions").mkdir(parents=True, exist_ok=True)
    out_json = ROOT / f"results/tables/{tag}_{args.mode}_rwf2000.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    with open(ROOT / f"results/predictions/{tag}_{args.mode}_rwf2000.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"RWF-2000 {tag}/{args.mode}: video AUC (max) = {res['video_auc_max']:.4f}, (top-3) = {res['video_auc_top3']:.4f}, "
          f"acc@{thr:.3g} = {res['acc@recommended']:.3f} -> {out_json}")


if __name__ == "__main__":
    main()
