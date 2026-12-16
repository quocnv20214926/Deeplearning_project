"""[Owner: TV3] Choose the alert threshold for a target FPR on the val set -> handed over to TV4 (week 5).

Two modes:
1) Leak-free (threshold chosen on the 80 Normal videos of the val set, verified on the 290 test videos):
    python -m src.select_threshold --config configs/m3_swin3d.yaml \\
        --ckpt weights/swin3d_t_mil.pt --features data/features/swin3d_t

2) Diagnostic analysis from a saved predictions .npz (e.g. on a machine without val features):
    python -m src.select_threshold --predictions results/predictions/swin3d_t_mil.npz --tag swin3d_t_mil

Writes a detailed JSON (raw + smoothed + hysteresis matching app/alerts.py) to:
    results/tables/<tag>_thresholds.json
and updates the shared table handed over to TV4:
    results/tables/thresholds.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.constants import NORMAL
from src.data.ucf_crime import ROOT, read_split
from src.extract_features import feature_dir
from src.models.heads import build_mil_head
from src.train_mil import load_feat, snippets_to_frames
from src.utils import metrics as M
from src.utils.config import load_config

DEFAULT_TARGETS = (0.01, 0.02, 0.05, 0.10)
SOURCE_FPS = 30.0


def moving_average(scores: np.ndarray, window: int = 1) -> np.ndarray:
    """Causal moving average, matching TV4's SlidingWindowInference."""
    s = np.asarray(scores, dtype=np.float64)
    if window <= 1 or len(s) == 0:
        return s.copy()
    out = np.empty_like(s)
    csum = np.cumsum(np.insert(s, 0, 0.0))
    for i in range(len(s)):
        a = max(0, i - window + 1)
        out[i] = (csum[i + 1] - csum[a]) / (i - a + 1)
    return out


def count_hysteresis_alerts(
    snippet_scores: np.ndarray,
    threshold: float,
    step_seconds: float,
    low_margin: float = 0.1,
    trigger_count: int = 3,
    clear_count: int = 3,
    cooldown_seconds: float = 5.0,
) -> int:
    """Exact simulation of TV4's HysteresisAlert (app/alerts.py) on a snippet score sequence."""
    low_thr = max(0.0, float(threshold) - float(low_margin))
    active = False
    cooldown_until = None
    high_cnt = 0
    low_cnt = 0
    alerts = 0
    for idx, sc in enumerate(snippet_scores):
        ts = idx * step_seconds
        if not active:
            if cooldown_until is not None and ts < cooldown_until:
                high_cnt = 0
                continue
            if sc >= threshold:
                high_cnt += 1
                if high_cnt >= trigger_count:
                    active = True
                    high_cnt = 0
                    low_cnt = 0
                    alerts += 1
            else:
                high_cnt = 0
        else:
            if sc <= low_thr:
                low_cnt += 1
                if low_cnt >= clear_count:
                    active = False
                    low_cnt = 0
                    cooldown_until = ts + cooldown_seconds
            else:
                low_cnt = 0
    return alerts


def threshold_for_normal_fpr(normal_scores: np.ndarray, target_fpr: float) -> float:
    """Lowest threshold in [0, 1] such that the share of (normal_scores >= thr) <= target_fpr."""
    s = np.sort(np.asarray(normal_scores, dtype=np.float64))
    if len(s) == 0:
        raise ValueError("No Normal scores to choose a threshold from")
    n = len(s)
    max_fp = int(np.floor(target_fpr * n))
    if max_fp <= 0:
        return float(min(1.0, s[-1] + 1e-6))
    if max_fp >= n:
        return 0.0
    # s[n - max_fp:] has exactly max_fp elements; on ties, move up to the next element
    idx = n - max_fp
    thr = float(s[idx])
    # If ties push the count of elements >= thr above max_fp, nudge slightly above thr
    if int((s >= thr).sum()) > max_fp:
        higher = s[s > thr]
        thr = float(higher[0]) if len(higher) > 0 else float(min(1.0, thr + 1e-6))
    return float(np.clip(thr, 0.0, 1.0))


def frames_to_snippet_series(frame_scores: np.ndarray, clip_stride: int = 8) -> np.ndarray:
    """Resample a frame score sequence into a snippet score sequence spaced by clip_stride (matches the TV4 app)."""
    s = np.asarray(frame_scores, dtype=np.float64)
    if len(s) == 0:
        return s
    return s[::max(1, int(clip_stride))]


def evaluate_threshold_on_scores(
    scores: dict,
    video_class: dict,
    threshold: float,
    labels: dict = None,
    normal_class: str = NORMAL,
    smooth_window: int = 1,
    clip_stride: int = 8,
    frame_step: int = 10,
    trigger_count: int = 3,
    low_margin: float = 0.1,
    cooldown_seconds: float = 5.0,
) -> dict:
    """Full evaluation of one threshold: normal FPR, overall FPR, TPR and false alarms per hour."""
    sm_scores = {v: moving_average(s, smooth_window) for v, s in scores.items()}
    norm_vids = [v for v in sm_scores if video_class[v].startswith(normal_class)]
    anom_vids = [v for v in sm_scores if not video_class[v].startswith(normal_class)]

    norm_all = np.concatenate([sm_scores[v] for v in norm_vids]) if norm_vids else np.array([])
    norm_fpr = float((norm_all >= threshold).mean()) if len(norm_all) else float("nan")

    step_sec = (clip_stride * frame_step) / SOURCE_FPS
    total_norm_hours = 0.0
    total_false_alerts = 0
    for v in norm_vids:
        total_norm_hours += (len(sm_scores[v]) * frame_step) / SOURCE_FPS / 3600.0
        snips = frames_to_snippet_series(sm_scores[v], clip_stride=clip_stride)
        total_false_alerts += count_hysteresis_alerts(
            snips, threshold, step_sec,
            low_margin=low_margin, trigger_count=trigger_count,
            cooldown_seconds=cooldown_seconds,
        )

    anom_video_hits = 0
    anom_alert_hits = 0
    for v in anom_vids:
        if float(sm_scores[v].max()) >= threshold:
            anom_video_hits += 1
        snips = frames_to_snippet_series(sm_scores[v], clip_stride=clip_stride)
        if count_hysteresis_alerts(
            snips, threshold, step_sec,
            low_margin=low_margin, trigger_count=trigger_count,
            cooldown_seconds=cooldown_seconds,
        ) > 0:
            anom_alert_hits += 1

    out = {
        "normal_video_fpr": norm_fpr,
        "video_tpr": float(anom_video_hits / max(len(anom_vids), 1)),
        "hysteresis_video_tpr": float(anom_alert_hits / max(len(anom_vids), 1)),
        "false_alerts_total": int(total_false_alerts),
        "normal_hours": round(float(total_norm_hours), 3),
        "false_alerts_per_hour": float(total_false_alerts / max(total_norm_hours, 1e-9)),
    }
    if labels is not None:
        y, s = M._concat(sm_scores, labels)
        pos = y == 1
        neg = y == 0
        out["overall_fpr"] = float((s[neg] >= threshold).mean()) if neg.any() else float("nan")
        out["frame_tpr"] = float((s[pos] >= threshold).mean()) if pos.any() else float("nan")
    return out


@torch.no_grad()
def score_split_from_features(head, fdir: Path, videos, clip_len: int, device: str):
    """Score every video of a split from extracted features -> ({video: frame_scores}, {video: class})."""
    head.eval()
    scores, vclass = {}, {}
    for v, c, n in videos:
        f = torch.from_numpy(load_feat(fdir / f"{v}.npy")).to(device)
        s = head(f[None])[0].cpu().numpy()
        scores[v] = snippets_to_frames(s, n, clip_len)
        vclass[v] = c
    return scores, vclass


def calibrate_thresholds(
    cal_scores: dict,
    cal_vclass: dict,
    targets=DEFAULT_TARGETS,
    smooth_windows=(1, 3),
    test_scores: dict = None,
    test_vclass: dict = None,
    test_labels: dict = None,
    normal_class: str = NORMAL,
    clip_stride: int = 8,
    frame_step: int = 10,
    trigger_count: int = 3,
    low_margin: float = 0.1,
    cooldown_seconds: float = 5.0,
    calibration_split: str = "val",
    app_target: float = 0.01,
) -> dict:
    """Build the threshold table for every (smooth_window, target_fpr) pair and verify on test if available."""
    norm_vids = [v for v in cal_scores if cal_vclass[v].startswith(normal_class)]
    entries = []
    for sw in smooth_windows:
        norm_all = np.concatenate([moving_average(cal_scores[v], sw) for v in norm_vids])
        for target in targets:
            thr = threshold_for_normal_fpr(norm_all, float(target))
            cal_metrics = evaluate_threshold_on_scores(
                cal_scores, cal_vclass, thr,
                labels=test_labels if calibration_split == "test_diagnostic" else None,
                normal_class=normal_class, smooth_window=sw,
                clip_stride=clip_stride, frame_step=frame_step,
                trigger_count=trigger_count, low_margin=low_margin,
                cooldown_seconds=cooldown_seconds,
            )
            item = {
                "smooth_window": int(sw),
                "target_normal_fpr": float(target),
                "threshold": round(float(thr), 6),
                "calibration": cal_metrics,
            }
            if test_scores is not None and test_vclass is not None:
                item["test"] = evaluate_threshold_on_scores(
                    test_scores, test_vclass, thr,
                    labels=test_labels, normal_class=normal_class,
                    smooth_window=sw, clip_stride=clip_stride,
                    frame_step=frame_step, trigger_count=trigger_count,
                    low_margin=low_margin, cooldown_seconds=cooldown_seconds,
                )
            entries.append(item)

    # Recommendation for TV4: smooth_window=3 (or the smallest available) and target app_target (default 1%).
    # Thresholds calibrated on the 80 Normal val videos loosen on test (val 1% -> test ~7-8% normal FPR),
    # so pick a strict target; a target missing from the table -> use the nearest target.
    preferred_sw = 3 if 3 in smooth_windows else smooth_windows[0]
    cands = [e for e in entries if e["smooth_window"] == preferred_sw] or entries
    rec = min(cands, key=lambda e: abs(e["target_normal_fpr"] - app_target))
    return {
        "calibration_split": calibration_split,
        "normal_videos_used": len(norm_vids),
        "hysteresis": {
            "trigger_count": int(trigger_count),
            "low_margin": float(low_margin),
            "cooldown_seconds": float(cooldown_seconds),
            "clip_stride": int(clip_stride),
            "frame_step": int(frame_step),
        },
        "recommended_for_app": {
            "threshold": rec["threshold"],
            "smooth_window": rec["smooth_window"],
            "target_normal_fpr": rec["target_normal_fpr"],
            "trigger_count": int(trigger_count),
            "low_margin": float(low_margin),
        },
        "table": entries,
    }


def load_predictions_npz(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    return {k: np.asarray(d[k], dtype=np.float64) for k in d.files}


def load_test_metadata(cfg):
    from src.evaluate import load_labels
    split_dir = ROOT / cfg["data"]["split_dir"]
    vclass = {v: c for v, c, _ in read_split(cfg, "test")}
    labels = load_labels(split_dir / "test_frame_labels.npz")
    return vclass, labels


def update_shared_thresholds_file(out_tables_dir: Path, tag: str, report: dict) -> Path:
    shared_path = out_tables_dir / "thresholds.json"
    data = json.loads(shared_path.read_text(encoding="utf-8")) if shared_path.exists() else {}
    data[tag] = report
    shared_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return shared_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/m3_swin3d.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KHOA=GIA_TRI")
    ap.add_argument("--ckpt", help="MIL checkpoint (weights/<model>_mil.pt) when running from val features")
    ap.add_argument("--features", help="feature folder (containing val/ and test/)")
    ap.add_argument("--predictions", help="test score .npz file (diagnostic mode)")
    ap.add_argument("--tag", help="model identifier in thresholds.json")
    ap.add_argument("--targets", nargs="+", type=float, default=list(DEFAULT_TARGETS))
    ap.add_argument("--app_target", type=float, default=0.01,
                    help="target normal FPR (on the calibration set) used for the recommended app threshold")
    ap.add_argument("--smooth_windows", nargs="+", type=int, default=[1, 3])
    ap.add_argument("--trigger_count", type=int, default=3)
    ap.add_argument("--low_margin", type=float, default=0.1)
    ap.add_argument("--out_dir", default=str(ROOT / "results"))
    ap.add_argument("--device")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    out_tables = Path(args.out_dir) / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    test_vclass, test_labels = load_test_metadata(cfg)
    clip_stride = int(cfg["data"].get("clip_stride", 8))
    frame_step = int(cfg["data"].get("frame_step", 10))
    normal_class = cfg["data"]["normal_class"]

    if args.predictions:
        pred_path = Path(args.predictions)
        tag = args.tag or pred_path.stem
        scores = load_predictions_npz(pred_path)
        report = calibrate_thresholds(
            scores, test_vclass,
            targets=args.targets, smooth_windows=args.smooth_windows,
            test_scores=scores, test_vclass=test_vclass, test_labels=test_labels,
            normal_class=normal_class, clip_stride=clip_stride, frame_step=frame_step,
            trigger_count=args.trigger_count, low_margin=args.low_margin, app_target=args.app_target,
            calibration_split="test_diagnostic",
        )
        report["source"] = str(pred_path.as_posix())
    else:
        if not args.ckpt:
            ap.error("Pass --ckpt (val features mode) or --predictions (.npz mode)")
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        fdir = Path(args.features or feature_dir(cfg))
        state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        head = build_mil_head(
            state["feat_dim"],
            head_type=state.get("head_type", "mlp"),
            **dict(state.get("head_kwargs") or {}),
        ).to(device)
        head.load_state_dict(state["head_state_dict"])
        tag = args.tag or Path(args.ckpt).stem
        clip_len = int(cfg["data"]["clip_len"])

        val_videos = read_split(cfg, "val")
        val_scores, val_vclass = score_split_from_features(head, fdir / "val", val_videos, clip_len, device)

        test_videos = read_split(cfg, "test")
        has_test = all((fdir / "test" / f"{v}.npy").exists() for v, _, _ in test_videos)
        t_scores, t_vclass = (
            score_split_from_features(head, fdir / "test", test_videos, clip_len, device)
            if has_test else (None, None)
        )
        report = calibrate_thresholds(
            val_scores, val_vclass,
            targets=args.targets, smooth_windows=args.smooth_windows,
            test_scores=t_scores, test_vclass=t_vclass, test_labels=test_labels if has_test else None,
            normal_class=normal_class, clip_stride=clip_stride, frame_step=frame_step,
            trigger_count=args.trigger_count, low_margin=args.low_margin, app_target=args.app_target,
            calibration_split="val",
        )
        report["ckpt"] = str(args.ckpt)

    report["model"] = tag
    per_model_path = out_tables / f"{tag}_thresholds.json"
    per_model_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    shared_path = update_shared_thresholds_file(out_tables, tag, report)

    rec = report["recommended_for_app"]
    print(f"[{tag}] Recommendation for TV4 (split={report['calibration_split']}): "
          f"threshold={rec['threshold']:.4f}, smooth_window={rec['smooth_window']}, "
          f"target_normal_fpr={rec['target_normal_fpr']:.0%}")
    for row in report["table"]:
        m = row.get("test", row["calibration"])
        print(f"  sw={row['smooth_window']} target_fpr={row['target_normal_fpr']:.0%} -> thr={row['threshold']:.4f} | "
              f"norm_fpr={m['normal_video_fpr']:.4f} | frame_tpr={m.get('frame_tpr', float('nan')):.4f} | "
              f"false_alerts/h={m['false_alerts_per_hour']:.2f}")
    print(f"Saved -> {per_model_path} & {shared_path}")


if __name__ == "__main__":
    main()
