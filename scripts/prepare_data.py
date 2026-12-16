"""[Owner: TV1] Prepare UCF-Crime data (Kaggle odins0n version, 64x64 images, 1/10 frames).

1. Download the data into data/raw/: the zip file (no need to extract) or an extracted folder data/raw/ucf_crime/
       kaggle datasets download -d odins0n/ucf-crime-dataset -p data/raw
2. Run:
       python scripts/prepare_data.py                      # annotations, index, pack, splits
       python scripts/prepare_data.py --no-pack            # do not create the ~16 GB of .npy (e.g. on Kaggle)
       python scripts/prepare_data.py --steps splits eda   # re-run selected steps
   annotations: download the authors' temporal labels if missing -> data/annotations/
   index:  frame/video tables, check missing/broken frames -> data/processed/{frames_index,videos}.csv
   pack:   one .npy file per video -> data/processed/frames/ (reads clips ~2x faster than PNG)
   splits: train/val (val_ratio per video, stratified by class)/test -> data/processed/splits/*.txt,
                   0/1 label per test image -> data/processed/test_frame_labels.npz
   eda:    tables + figures -> results/tables/eda/, results/figures/eda/
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.prepare import step_annotations, step_index, step_pack, step_splits
from src.data.ucf_crime import find_raw
from src.utils.config import load_config

STEPS = ["annotations", "index", "pack", "splits", "eda"]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows console (cp1252) cannot print Unicode
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--raw", default=None, help="Kaggle zip or folder (default: data.frames_root or data/raw/*.zip)")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS[:4])
    ap.add_argument("--no-pack", action="store_true", help="skip the pack step (the dataset reads PNGs directly)")
    ap.add_argument("--force-index", action="store_true", help="rebuild the index even if it exists")
    ap.add_argument("--workers", default=8, type=int, help="number of decoding threads for pack")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw = Path(args.raw) if args.raw else None
    for step in args.steps:
        if step == "pack" and args.no_pack:
            continue
        print(f"\n=== {step}", flush=True)
        t = time.time()
        if step == "annotations":
            step_annotations(cfg)
        elif step == "index":
            step_index(cfg, raw or find_raw(cfg), force=args.force_index)
        elif step == "pack":
            step_pack(cfg, raw or find_raw(cfg), workers=args.workers)
        elif step == "splits":
            step_splits(cfg)
        elif step == "eda":
            from src.data.eda import run_all
            summary, _ = run_all(cfg)
            print(summary)
        print(f"=== {step} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
