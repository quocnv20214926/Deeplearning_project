"""[Owner: TV2] Merge results/tables/*.json -> summary table (summary.csv).
Each row = (model, mode, precision): accuracy metrics (from evaluate) + system metrics (from benchmark).
AUC/FPR come from the evaluate.py run (AMP fp16 on GPU by default; see the `amp` column) and are NOT recomputed for each
ONNX/FP16 format; the precision column only refers to speed/memory.
"""
import csv
import json
import shutil
from pathlib import Path

COLUMNS = ["model", "mode", "precision", "device", "gpu", "frame_auc", "fpr", "normal_video_fpr",
           "fpr_at_tpr90", "acc_14cls", "amp", "params_m", "file_mb", "vram_peak_mb", "ram_mb",
           "latency_ms_mean", "latency_ms_p95", "fps"]


def _first(d, prefix, exclude=None):
    for k, v in d.items():
        if k.startswith(prefix) and not (exclude and k.startswith(exclude)):
            return v
    return None


def collect_rows(tables_dir="results/tables"):
    tables = Path(tables_dir)
    rows = []
    for bp in sorted(tables.glob("*_bench.json")):
        b = json.loads(bp.read_text(encoding="utf-8"))
        ep = tables / f"{b['model']}_{b['mode']}.json"
        e = json.loads(ep.read_text(encoding="utf-8")) if ep.exists() else {}
        row = {c: b.get(c) for c in COLUMNS}
        row.update({
            "frame_auc": e.get("frame_auc"),
            "fpr": _first(e, "fpr@", exclude="fpr@tpr"),
            "normal_video_fpr": _first(e, "normal_video_fpr@"),
            "fpr_at_tpr90": e.get("fpr@tpr90"),
            "acc_14cls": e.get("acc_14cls"),
            "amp": e.get("amp"),
        })
        rows.append(row)
    return sorted(rows, key=lambda r: (r["mode"], r["model"], r["precision"]))


def build_summary(tables_dir="results/tables", out_csv="results/tables/summary.csv"):
    rows = collect_rows(tables_dir)
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return rows


def needs_eval(json_path, force=False) -> bool:
    """True when there is no end-to-end result (from evaluate.py) yet: no file, or a file written by TV3's train_mil.py
    from features (source == "features")."""
    p = Path(json_path)
    if force or not p.exists():
        return True
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("source") == "features"
    except (ValueError, OSError):
        return True


def keep_feature_result(tables_dir, tag):
    """Before evaluate.py overwrites <tag>_mil.json: keep the feature-based result as <tag>_mil_features.json
    (to compare with the end-to-end result). Returns the saved path or None."""
    tables = Path(tables_dir)
    src = tables / f"{tag}_mil.json"
    if not src.exists():
        return None
    try:
        if json.loads(src.read_text(encoding="utf-8")).get("source") != "features":
            return None
    except (ValueError, OSError):
        return None
    dst = tables / f"{tag}_mil_features.json"
    shutil.copy(src, dst)
    return dst
