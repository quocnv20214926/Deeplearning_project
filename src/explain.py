"""[Owner: TV3] Model explainability (week 6): 3D Grad-CAM for 3D-CNNs & token Grad-CAM for Video Swin-T.

Supports both checkpoint modes (`cls` and `mil`) on:
- any MP4/AVI video (e.g. the sample video Abuse002_x264.mp4 on a local machine)
- a folder of UCF-Crime Test PNG images (on Kaggle, to produce correct/incorrect cases: TP, TN, FP, FN)

Examples:
    python -m src.explain --config configs/m3_swin3d.yaml --ckpt weights/swin3d_t_cls.pt \\
        --mode cls --video Abuse002_x264.mp4 --out_dir results/figures/explain
    python -m src.explain --config configs/m3_swin3d.yaml --ckpt weights/swin3d_t_mil.pt \\
        --mode mil --video Abuse002_x264.mp4 --out_dir results/figures/explain
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data.constants import CLASSES
from src.data.transforms import build_eval_transform
from src.utils.config import load_config
from src.utils.model_io import load_model


def _find_target_layer(backbone, model_name: str):
    """Pick the last spatio-temporal feature layer for each backbone family."""
    name = (model_name or "").lower()
    if name == "swin3d_t":
        return backbone.net.norm, "bthwc"
    if name == "r2plus1d_18":
        return backbone.net.layer4, "bcthw"
    if name in ("i3d_r50", "x3d_s"):
        return backbone.net.blocks[-2], "bcthw"
    if name == "mobilenet_gru":
        return backbone.cnn, "btchw"
    # Fallback: find the last Conv3d
    last_conv = None
    for m in backbone.modules():
        if isinstance(m, torch.nn.Conv3d):
            last_conv = m
    if last_conv is None:
        raise ValueError(f"No target layer found for backbone {model_name!r}")
    return last_conv, "bcthw"


class GradCAM3D:
    """3D Grad-CAM & Swin3D spatio-temporal token Grad-CAM for VideoModel (cls or mil)."""

    def __init__(self, model, model_name: str, mode: str = "cls"):
        self.model = model
        self.model_name = model_name
        self.mode = mode
        self.layer, self.layout = _find_target_layer(model.backbone, model_name)
        self._act = None
        self._grad = None
        self._handles = [
            self.layer.register_forward_hook(self._on_forward),
            self.layer.register_full_backward_hook(self._on_backward),
        ]

    def _on_forward(self, _module, _inp, output):
        self._act = output

    def _on_backward(self, _module, _grad_in, grad_out):
        self._grad = grad_out[0]

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def generate(self, clip_tensor: torch.Tensor, target_class=None):
        """clip_tensor: (1, 3, T, H, W) normalised -> dict(cam, temporal_importance, score, ...)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = clip_tensor.detach().clone().requires_grad_(True)
        _, _, T, H, W = x.shape

        out = self.model(x)
        if self.mode == "cls":
            probs = out.float().softmax(dim=-1)[0]
            anomaly_score = float(1.0 - probs[0].item())
            pred_idx = int(probs.argmax().item())
            pred_class = CLASSES[pred_idx] if pred_idx < len(CLASSES) else str(pred_idx)
            pred_prob = float(probs[pred_idx].item())
            if target_class is not None:
                target = out[0, int(target_class)]
            else:
                # Log-odds of anomaly vs Normal: monotonic in 1 - P(Normal), avoids gradient saturation
                target = torch.logsumexp(out[0, 1:], dim=0) - out[0, 0]
        else:
            logit = out.reshape(-1)[0]
            anomaly_score = float(logit.float().sigmoid().item())
            pred_class = "Anomaly" if anomaly_score >= 0.5 else "NormalVideos"
            pred_prob = anomaly_score
            target = logit

        target.backward()
        if self._act is None or self._grad is None:
            raise RuntimeError("Hooks captured no activation/gradient; check requires_grad of the backbone")

        act = self._act.detach().float()
        grad = self._grad.detach().float()

        if self.layout == "bthwc":
            # Video Swin-T: (B, T', H', W', C)
            weights = grad.mean(dim=(1, 2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=-1))          # (B, T', H', W')
        elif self.layout == "bcthw":
            # 3D-CNN (R(2+1)D, I3D, X3D): (B, C, T', H', W')
            weights = grad.mean(dim=(2, 3, 4), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1))           # (B, T', H', W')
        else:
            # MobileNetV3+GRU: (B*T, C, H', W')
            bt, c, h_p, w_p = act.shape
            b = x.shape[0]
            t_p = bt // b
            act_5d = act.view(b, t_p, c, h_p, w_p)
            grad_5d = grad.view(b, t_p, c, h_p, w_p)
            weights = grad_5d.mean(dim=(1, 3, 4), keepdim=True)
            cam = F.relu((weights * act_5d).sum(dim=2))        # (B, T', H', W')

        cam_up = F.interpolate(
            cam.unsqueeze(1), size=(T, H, W), mode="trilinear", align_corners=False
        )[0, 0].cpu().numpy()

        c_min, c_max = float(cam_up.min()), float(cam_up.max())
        if c_max - c_min > 1e-8:
            cam_norm = (cam_up - c_min) / (c_max - c_min)
        else:
            cam_norm = np.zeros_like(cam_up)

        temporal = cam_norm.mean(axis=(1, 2))
        t_sum = float(temporal.sum())
        temporal_norm = temporal / t_sum if t_sum > 1e-8 else np.full(T, 1.0 / T)

        return {
            "cam": cam_norm,
            "temporal_importance": temporal_norm,
            "score": anomaly_score,
            "pred_class": pred_class,
            "pred_prob": pred_prob,
        }


def overlay_heatmap(frame_rgb: np.ndarray, cam_2d: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Overlay a JET heatmap on an RGB uint8 image."""
    h, w = frame_rgb.shape[:2]
    cam_resized = cv2.resize(np.clip(cam_2d, 0.0, 1.0).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    heat_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * frame_rgb.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def read_video_sampled(video_path: Path, frame_step: int = 10):
    """Read an MP4/AVI video, sample 1/frame_step frames (RGB uint8) + original FPS."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames, raw_indices = [], []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_step == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            raw_indices.append(idx)
        idx += 1
    cap.release()
    if not frames:
        raise ValueError(f"Empty video: {video_path}")
    return np.stack(frames), np.asarray(raw_indices), fps


def read_frames_dir(frames_dir: Path, video_prefix: str = None, frame_step: int = 10):
    """Read a UCF-Crime PNG sequence (Test/<Class>/<Video>_*.png) in frame order."""
    paths = sorted(frames_dir.glob(f"{video_prefix}_*.png" if video_prefix else "*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG images in {frames_dir} (prefix={video_prefix!r})")
    pairs = []
    for p in paths:
        _, _, idx_str = p.stem.rpartition("_")
        pairs.append((int(idx_str) if idx_str.isdigit() else 0, p))
    pairs.sort(key=lambda t: t[0])
    frames = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for _, p in pairs]
    raw_indices = np.asarray([i for i, _ in pairs])
    return np.stack(frames), raw_indices, 30.0


def _clip_indices(start: int, clip_len: int, n: int) -> np.ndarray:
    return np.clip(start + np.arange(clip_len), 0, n - 1)


@torch.no_grad()
def score_all_clips(model, frames_rgb: np.ndarray, cfg: dict, mode: str, device: str):
    """Score every sliding window over the sampled frame sequence."""
    transform = build_eval_transform(cfg)
    clip_len = int(cfg["data"]["clip_len"])
    stride = int(cfg["data"].get("clip_stride", 8))
    n = len(frames_rgb)
    starts = list(range(0, max(n - clip_len, 0) + 1, stride)) or [0]
    scores, pred_classes = [], []
    model.eval()
    for st in starts:
        clip = frames_rgb[_clip_indices(st, clip_len, n)]
        x = transform(clip).unsqueeze(0).to(device)
        out = model(x).float()
        if mode == "cls":
            p = out.softmax(dim=-1)[0]
            scores.append(float(1.0 - p[0].item()))
            pred_classes.append(CLASSES[int(p.argmax().item())])
        else:
            sc = float(out.reshape(-1)[0].sigmoid().item())
            scores.append(sc)
            pred_classes.append("Anomaly" if sc >= 0.5 else "NormalVideos")
    return starts, np.asarray(scores, dtype=np.float64), pred_classes


def save_explain_figure(
    out_path: Path,
    title: str,
    times_sec: np.ndarray,
    clip_scores: np.ndarray,
    peak_frames: np.ndarray,
    peak_res: dict,
    peak_time_range: tuple,
    low_frames: np.ndarray = None,
    low_res: dict = None,
    low_time_range: tuple = None,
    threshold: float = 0.5,
    gt_intervals_sec=None,
    num_panels: int = 6,
):
    """Draw a report-quality explanation figure (timeline + original frames + Grad-CAM overlay + contrast)."""
    has_low = low_frames is not None and low_res is not None
    n_rows = 4 if has_low else 3
    fig = plt.figure(figsize=(3.0 * num_panels, 2.75 * n_rows + 1.0), dpi=160)
    gs = fig.add_gridspec(n_rows, num_panels, height_ratios=[1.15] + [1.0] * (n_rows - 1), hspace=0.35, wspace=0.08)

    # Row 0: anomaly score over time
    ax_t = fig.add_subplot(gs[0, :])
    ax_t.plot(times_sec, clip_scores, color="#1f77b4", lw=2.0, marker="o", ms=3.5, label="Anomaly score")
    ax_t.axhline(threshold, color="#d62728", ls="--", lw=1.3, label=f"Alert threshold ({threshold:.2f})")
    ax_t.axvspan(peak_time_range[0], peak_time_range[1], color="#ff7f0e", alpha=0.25, label="Peak anomaly segment")
    if has_low and low_time_range is not None:
        ax_t.axvspan(low_time_range[0], low_time_range[1], color="#2ca02c", alpha=0.20, label="Low-score segment (contrast)")
    if gt_intervals_sec:
        for k, (a, b) in enumerate(gt_intervals_sec):
            ax_t.axvspan(a, b, color="#d62728", alpha=0.14, label="Ground-truth anomaly" if k == 0 else None)
    ax_t.set_ylim(-0.04, 1.06)
    ax_t.set_xlabel("Time (s)")
    ax_t.set_ylabel("Anomaly score")
    ax_t.set_title(title, fontsize=12, fontweight="bold")
    ax_t.grid(alpha=0.3)
    ax_t.legend(loc="upper right", fontsize=8.5, ncol=3)

    pick = np.linspace(0, len(peak_frames) - 1, num_panels).round().astype(int)

    # Row 1: original frames of the peak clip
    for col, fi in enumerate(pick):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(peak_frames[fi])
        ax.axis("off")
        if col == 0:
            ax.set_title(f"Original (peak {peak_time_range[0]:.1f}–{peak_time_range[1]:.1f}s)\n"
                         f"score={peak_res['score']:.3f} ({peak_res['pred_class']})", fontsize=8.5, loc="left")
        else:
            ax.set_title(f"t+{fi}", fontsize=8.5)

    # Row 2: Grad-CAM / Swin attention overlay on the peak clip
    for col, fi in enumerate(pick):
        ax = fig.add_subplot(gs[2, col])
        ax.imshow(overlay_heatmap(peak_frames[fi], peak_res["cam"][fi]))
        ax.axis("off")
        imp = peak_res["temporal_importance"][fi] * 100.0
        if col == 0:
            ax.set_title(f"Grad-CAM / Attention (peak)\nTemporal weight={imp:.1f}%", fontsize=8.5, loc="left")
        else:
            ax.set_title(f"w={imp:.1f}%", fontsize=8.5)

    # Row 3 (optional): contrast with the normal / lowest-score clip
    if has_low:
        for col, fi in enumerate(pick):
            ax = fig.add_subplot(gs[3, col])
            ax.imshow(overlay_heatmap(low_frames[fi], low_res["cam"][fi]))
            ax.axis("off")
            if col == 0:
                ax.set_title(f"Contrast (low score {low_time_range[0]:.1f}–{low_time_range[1]:.1f}s)\n"
                             f"score={low_res['score']:.3f} ({low_res['pred_class']})", fontsize=8.5, loc="left")
            else:
                ax.set_title(f"t+{fi}", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def explain_video_file(
    cfg: dict,
    ckpt: str,
    mode: str,
    out_dir: Path,
    device: str,
    video_path: Path = None,
    frames_dir: Path = None,
    video_prefix: str = None,
    threshold: float = 0.5,
    num_panels: int = 6,
    gt_intervals_sec=None,
    tag: str = None,
):
    """Full explanation pipeline for one video -> visual figure + JSON summary."""
    frame_step = int(cfg["data"].get("frame_step", 10))
    clip_len = int(cfg["data"]["clip_len"])
    if video_path is not None:
        frames, raw_idx, fps = read_video_sampled(Path(video_path), frame_step=frame_step)
        stem = tag or Path(video_path).stem
    elif frames_dir is not None:
        frames, raw_idx, fps = read_frames_dir(Path(frames_dir), video_prefix=video_prefix, frame_step=frame_step)
        stem = tag or (video_prefix or Path(frames_dir).name)
    else:
        raise ValueError("Pass --video or --frames_dir")

    model = load_model(cfg, mode, ckpt, device)
    # Enable gradients on the backbone so Grad-CAM works even if the checkpoint was frozen before
    for p in model.parameters():
        p.requires_grad_(True)

    starts, scores, preds = score_all_clips(model, frames, cfg, mode, device)
    times = np.asarray([raw_idx[min(st + clip_len // 2, len(raw_idx) - 1)] / fps for st in starts])

    peak_i = int(np.argmax(scores))
    low_i = int(np.argmin(scores))
    transform = build_eval_transform(cfg)

    peak_idx = _clip_indices(starts[peak_i], clip_len, len(frames))
    peak_frames = frames[peak_idx]
    peak_x = transform(peak_frames).unsqueeze(0).to(device)
    peak_range = (float(raw_idx[peak_idx[0]] / fps), float(raw_idx[peak_idx[-1]] / fps))

    low_frames, low_res, low_range = None, None, None
    with GradCAM3D(model, cfg["model"]["name"], mode=mode) as cam:
        peak_res = cam.generate(peak_x)
        if low_i != peak_i and len(starts) >= 3:
            low_idx = _clip_indices(starts[low_i], clip_len, len(frames))
            low_frames = frames[low_idx]
            low_x = transform(low_frames).unsqueeze(0).to(device)
            low_res = cam.generate(low_x)
            low_range = (float(raw_idx[low_idx[0]] / fps), float(raw_idx[low_idx[-1]] / fps))

    out_dir = Path(out_dir)
    fig_path = out_dir / f"{stem}_{cfg['model']['name']}_{mode}_explain.png"
    title = f"{stem} — {cfg['model']['name']} ({mode.upper()}) | Peak score = {peak_res['score']:.3f} ({peak_res['pred_class']})"
    save_explain_figure(
        fig_path, title, times, scores,
        peak_frames, peak_res, peak_range,
        low_frames=low_frames, low_res=low_res, low_time_range=low_range,
        threshold=threshold, gt_intervals_sec=gt_intervals_sec, num_panels=num_panels,
    )

    summary = {
        "video": stem,
        "model": cfg["model"]["name"],
        "mode": mode,
        "ckpt": str(ckpt),
        "n_sampled_frames": int(len(frames)),
        "n_clips": int(len(starts)),
        "peak_clip": {
            "time_range_sec": [round(peak_range[0], 2), round(peak_range[1], 2)],
            "score": round(float(peak_res["score"]), 4),
            "pred_class": peak_res["pred_class"],
            "pred_prob": round(float(peak_res["pred_prob"]), 4),
            "temporal_importance": [round(float(v), 4) for v in peak_res["temporal_importance"]],
        },
        "low_clip": (
            {
                "time_range_sec": [round(low_range[0], 2), round(low_range[1], 2)],
                "score": round(float(low_res["score"]), 4),
                "pred_class": low_res["pred_class"],
            }
            if low_res is not None else None
        ),
        "figure": str(fig_path.as_posix()),
    }
    meta_path = out_dir / f"{stem}_{cfg['model']['name']}_{mode}_explain.json"
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved explanation figure -> {fig_path} (peak={peak_res['score']:.3f}, pred={peak_res['pred_class']})")
    return fig_path, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["cls", "mil"], default="cls")
    ap.add_argument("--video", help="path to a video file (.mp4/.avi)")
    ap.add_argument("--frames_dir", help="folder of UCF-Crime PNG images")
    ap.add_argument("--video_prefix", help="video name inside frames_dir (e.g. Arson011_x264)")
    ap.add_argument("--tag", help="output file name")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--num_panels", type=int, default=6)
    ap.add_argument("--out_dir", default="results/figures/explain")
    ap.add_argument("--device")
    ap.add_argument("--set", nargs="*", default=[], metavar="KHOA=GIA_TRI")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    explain_video_file(
        cfg, args.ckpt, args.mode, Path(args.out_dir), device,
        video_path=Path(args.video) if args.video else None,
        frames_dir=Path(args.frames_dir) if args.frames_dir else None,
        video_prefix=args.video_prefix,
        threshold=args.threshold,
        num_panels=args.num_panels,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
