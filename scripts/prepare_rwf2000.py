"""[Owner: TV2] Prepare RWF-2000 for cross-dataset evaluation.

Read .avi videos, sample 1/frame_step frames (default 10, like the Kaggle version of UCF-Crime),
resize to size x size (default 64, like the Kaggle images) and save PNGs in the Kaggle layout:
    <dst>/frames/Test/<Fight|NonFight>/<clip>_<original frame index>.png
then write <dst>/test_list.csv (video, label, n_frames, fps, ...), Fight=1, NonFight=0.

    python scripts/prepare_rwf2000.py --src data/external/rwf2000_raw --dst data/external/rwf2000

By default only the held-out set is processed (RWF-2000 'val' or 'test' folder, keeping the original split).
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np

CLASSES = {"Fight": 1, "NonFight": 0}
VIDEO_EXT = {".avi", ".mp4", ".mkv", ".mov"}


def find_split_dirs(src: Path, names=("val", "test")):
    """Find the <split>/<Fight|NonFight> folders (case-insensitive)."""
    found = {}
    for d in src.rglob("*"):
        if d.is_dir() and d.name.lower() in names and any((d / c).is_dir() for c in CLASSES):
            found[d.name.lower()] = d
    return found


def safe_name(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9\-]+", "-", stem).strip("-")   # drop '_' so that '_<idx>' can be split off


def extract_clip(path: Path, out_dir: Path, name: str, step: int, size: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    kept, i = 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            fr = cv2.resize(fr, (size, size), interpolation=cv2.INTER_AREA)   # squashed like Kaggle (assumed)
            cv2.imwrite(str(out_dir / f"{name}_{i}.png"), fr)
            kept += 1
        i += 1
    cap.release()
    return {"n_src_frames": i, "n_frames": kept, "fps": round(float(fps), 2)} if kept else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="extracted RWF-2000 folder")
    ap.add_argument("--dst", default="data/external/rwf2000")
    ap.add_argument("--splits", nargs="+", default=["val", "test"],
                    help="split folders to process (default: val/test = held-out set)")
    ap.add_argument("--frame_step", type=int, default=10)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--clip_len", type=int, default=16, help="only used to warn about clips that are too short")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    splits = find_split_dirs(src, tuple(s.lower() for s in args.splits))
    if not splits:
        raise SystemExit(f"No <{'|'.join(args.splits)}>/Fight|NonFight in {src}")
    print("Using splits:", {k: str(v) for k, v in splits.items()})

    rows, bad = [], []
    for split, sdir in splits.items():
        for cname, label in CLASSES.items():
            vids = sorted(p for p in (sdir / cname).glob("*") if p.suffix.lower() in VIDEO_EXT)
            out_dir = dst / "frames" / "Test" / cname
            out_dir.mkdir(parents=True, exist_ok=True)
            for n, p in enumerate(vids, 1):
                # RWF-2000 cuts one YouTube video into several clips, and the same clip id can appear in both
                # Fight and NonFight -> prefix the class (and split if several) to keep names unique.
                prefix = cname if len(splits) == 1 else f"{split}-{cname}"
                name = f"{prefix}-{safe_name(p.stem)}"
                info = extract_clip(p, out_dir, name, args.frame_step, args.size)
                if info is None:
                    bad.append(str(p))
                    continue
                rows.append({"video": name, "label": label, "class": cname, "split": split,
                             "src": str(p), **info})
                if n % 50 == 0:
                    print(f"  {split}/{cname}: {n}/{len(vids)}", flush=True)

    names = [r["video"] for r in rows]
    dup = {x for x in names if names.count(x) > 1}
    if dup:
        raise SystemExit(f"Duplicate clip names after cleaning: {sorted(dup)[:5]}")

    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "test_list.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    nf = np.array([r["n_frames"] for r in rows])
    print(f"\nDone: {len(rows)} clips ({sum(r['label'] for r in rows)} Fight) -> {dst/'test_list.csv'}")
    print(f"Frames/clip after sampling: min={nf.min()} median={int(np.median(nf))} max={nf.max()}")
    short = int((nf < args.clip_len).sum())
    if short:
        print(f"WARNING: {short} clips have < {args.clip_len} frames (clip_len) -> TV1's UCFCrimeClips repeats the last frame (same rule for every dataset), nothing else to do.")
    if bad:
        print(f"Could not read {len(bad)} files:", *bad[:5], sep="\n  ")


if __name__ == "__main__":
    main()
