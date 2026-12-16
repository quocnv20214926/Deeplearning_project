"""[Owner: TV3] MIL ablation sweep & hyper-parameter tuning (weeks 4-5).

Systematic comparison on the same extracted features:
- Head architecture: MLP (Sultani 2018) vs RTFM (multi-scale temporal conv + top-k + feature magnitude)
- Number of segments: 32 vs 64
- Optimizer / LR / Regularization (lambda_smooth, lambda_sparse)

Examples:
    python scripts/tune_mil.py --config configs/m3_swin3d.yaml --preset ablation
    python scripts/tune_mil.py --config configs/m3_swin3d.yaml --preset full --tag swin3d_t
"""
import argparse
import copy
import csv
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract_features import feature_dir
from src.train_mil import train_mil
from src.utils.config import apply_overrides, load_config
from src.utils.seed import set_seed

PRESETS = {
    "quick": [
        {"name": "mlp_s32", "overrides": ["mil.head=mlp", "mil.num_segments=32"]},
        {"name": "rtfm_s32_k3", "overrides": ["mil.head=rtfm", "mil.num_segments=32", "mil.topk=3"]},
    ],
    "ablation": [
        {"name": "mlp_s32_adagrad", "overrides": ["mil.head=mlp", "mil.num_segments=32", "mil.optimizer=adagrad", "mil.lr=1e-3"]},
        {"name": "mlp_s64_adagrad", "overrides": ["mil.head=mlp", "mil.num_segments=64", "mil.optimizer=adagrad", "mil.lr=1e-3"]},
        {"name": "rtfm_s32_k3_adamw", "overrides": ["mil.head=rtfm", "mil.num_segments=32", "mil.topk=3", "mil.optimizer=adamw", "mil.lr=5e-4"]},
        {"name": "rtfm_s64_k6_adamw", "overrides": ["mil.head=rtfm", "mil.num_segments=64", "mil.topk=6", "mil.optimizer=adamw", "mil.lr=5e-4"]},
    ],
    "full": [
        {"name": "mlp_s32_adagrad_1e-3", "overrides": ["mil.head=mlp", "mil.num_segments=32", "mil.optimizer=adagrad", "mil.lr=1e-3", "mil.lambda_smooth=8e-5", "mil.lambda_sparse=8e-5"]},
        {"name": "mlp_s64_adagrad_1e-3", "overrides": ["mil.head=mlp", "mil.num_segments=64", "mil.optimizer=adagrad", "mil.lr=1e-3", "mil.lambda_smooth=8e-5", "mil.lambda_sparse=8e-5"]},
        {"name": "mlp_s32_sparse_high", "overrides": ["mil.head=mlp", "mil.num_segments=32", "mil.optimizer=adagrad", "mil.lr=1e-3", "mil.lambda_smooth=8e-5", "mil.lambda_sparse=8e-4"]},
        {"name": "mlp_s32_adamw_5e-4", "overrides": ["mil.head=mlp", "mil.num_segments=32", "mil.optimizer=adamw", "mil.lr=5e-4", "mil.lambda_smooth=8e-5", "mil.lambda_sparse=8e-5"]},
        {"name": "rtfm_s32_k3_adamw_5e-4", "overrides": ["mil.head=rtfm", "mil.num_segments=32", "mil.topk=3", "mil.optimizer=adamw", "mil.lr=5e-4", "mil.lambda_smooth=8e-5", "mil.lambda_sparse=8e-5"]},
        {"name": "rtfm_s32_k3_adamw_1e-4", "overrides": ["mil.head=rtfm", "mil.num_segments=32", "mil.topk=3", "mil.optimizer=adamw", "mil.lr=1e-4", "mil.lambda_smooth=8e-5", "mil.lambda_sparse=8e-5"]},
        {"name": "rtfm_s32_k3_sparse_high", "overrides": ["mil.head=rtfm", "mil.num_segments=32", "mil.topk=3", "mil.optimizer=adamw", "mil.lr=5e-4", "mil.lambda_smooth=1e-4", "mil.lambda_sparse=8e-4"]},
        {"name": "rtfm_s64_k6_adamw_5e-4", "overrides": ["mil.head=rtfm", "mil.num_segments=64", "mil.topk=6", "mil.optimizer=adamw", "mil.lr=5e-4", "mil.lambda_smooth=8e-5", "mil.lambda_sparse=8e-5"]},
    ],
}


def run_sweep(cfg_base, fdir, experiments, device, tag, out_dir, results_dir, iterations=None):
    rows = []
    out_dir = Path(out_dir)
    results_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)

    for exp in experiments:
        cfg = apply_overrides(copy.deepcopy(cfg_base), exp["overrides"])
        cfg["model"]["mode"] = "mil"
        set_seed(cfg.get("seed", 42))
        run_tag = f"{tag}_{exp['name']}"
        print(f"\n=== [{run_tag}] {exp['overrides']} ===", flush=True)
        ckpt_path, best_val, res = train_mil(
            cfg, fdir, device=device, tag=run_tag, out_dir=out_dir,
            results_dir=results_dir, iterations=iterations,
        )
        m = cfg.get("mil", {})
        thr = cfg["eval"]["fpr_threshold"]
        row = {
            "run": run_tag,
            "name": exp["name"],
            "head": m.get("head", "mlp"),
            "num_segments": int(m.get("num_segments", 32)),
            "topk": int(m.get("topk", max(1, int(m.get("num_segments", 32)) // 10))),
            "optimizer": m.get("optimizer", "adagrad"),
            "lr": float(m.get("lr", 1e-3)),
            "lambda_smooth": float(m.get("lambda_smooth", 8e-5)),
            "lambda_sparse": float(m.get("lambda_sparse", 8e-5)),
            "val_video_auc": float(best_val),
            "test_frame_auc": float(res["frame_auc"]) if res else None,
            f"fpr@{thr}": float(res[f"fpr@{thr}"]) if res else None,
            f"normal_video_fpr@{thr}": float(res[f"normal_video_fpr@{thr}"]) if res else None,
            "fpr@tpr90": float(res["fpr@tpr90"]) if res else None,
            "ckpt": str(ckpt_path),
        }
        rows.append(row)

    # Select configurations ONLY on the val set (val_video_auc) — test numbers are never used, to avoid leakage;
    # test_frame_auc is for reporting only. Ties on val -> prefer the simpler head (mlp), then by name.
    rows.sort(key=lambda r: (-r["val_video_auc"], r["head"] != "mlp", r["name"]))
    for r in rows:
        r["selected_by"] = "val_video_auc"

    csv_path = results_dir / "tables" / f"{tag}_mil_ablation.csv"
    json_path = results_dir / "tables" / f"{tag}_mil_ablation.json"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

        best_row = rows[0]
        best_dst = out_dir / f"{tag}_mil_best.pt"
        if Path(best_row["ckpt"]).is_file():
            shutil.copy2(best_row["ckpt"], best_dst)
        print(f"\nBest MIL (theo val): {best_row['run']} | val_video_auc={best_row['val_video_auc']:.4f} "
              f"| test_frame_auc={best_row['test_frame_auc']} -> {best_dst}")
    print(f"Saved ablation table -> {csv_path} and {json_path}")
    return rows, csv_path, json_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--features", help="feature folder (default data/features/<model>)")
    ap.add_argument("--preset", choices=list(PRESETS), default="ablation")
    ap.add_argument("--set", nargs="*", default=[], metavar="KHOA=GIA_TRI")
    ap.add_argument("--tag", help="result name prefix (default: model name)")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--out_dir", default=str(ROOT / "weights"))
    ap.add_argument("--results_dir", default=str(ROOT / "results"))
    ap.add_argument("--device")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    tag = args.tag or cfg["model"]["name"]
    fdir = args.features or feature_dir(cfg)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_sweep(cfg, fdir, PRESETS[args.preset], device, tag, args.out_dir, args.results_dir, args.iterations)


if __name__ == "__main__":
    main()
