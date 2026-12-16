"""[Owner: TV2] Shared metrics: frame-level AUC, FPR, per-class AUC, alert thresholds.

Convention: scores/labels are dicts {video_name: 1-D np.ndarray}; each video's length
must be EQUAL between scores and labels (unit: Kaggle frames sampled at 1/10).
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _concat(scores: dict, labels: dict, vids=None):
    """Concatenate labels/scores over a video list (repeats allowed -> used for bootstrap).
    Checks that lengths match so errors never go unnoticed."""
    vids = sorted(labels) if vids is None else list(vids)
    for v in vids:
        if v not in scores:
            raise KeyError(f"Missing predicted scores for video: {v}")
        if len(scores[v]) != len(labels[v]):
            raise ValueError(
                f"{v}: {len(scores[v])} scores vs {len(labels[v])} labels (length mismatch)"
            )
    y = np.concatenate([np.asarray(labels[v]) for v in vids]).astype(int)
    s = np.concatenate([np.asarray(scores[v]) for v in vids]).astype(float)
    return y, s


def _check_two_classes(y):
    if len(np.unique(y)) < 2:
        raise ValueError("Both normal (0) and anomalous (1) frames are needed to compute AUC/ROC")


# --------------------------------------------------------------------------- #
# Frame-level metrics
# --------------------------------------------------------------------------- #
def frame_auc(scores: dict, labels: dict, vids=None) -> float:
    """Pooled AUC over all frames of all test videos."""
    y, s = _concat(scores, labels, vids)
    _check_two_classes(y)
    return float(roc_auc_score(y, s))


def per_class_auc(scores, labels, video_class: dict, normal="Normal") -> dict:
    """AUC per anomaly class: that class's frames + all frames of Normal videos.
    Only classes present in `labels` are considered (avoids errors when video_class also contains train videos)."""
    normals = [v for v in labels if video_class[v].startswith(normal)]
    classes = sorted({video_class[v] for v in labels})
    out = {}
    for c in classes:
        if c.startswith(normal):
            continue
        vids = [v for v in labels if video_class[v] == c] + normals
        y, _ = _concat(scores, labels, vids)
        out[c] = frame_auc(scores, labels, vids) if len(np.unique(y)) == 2 else float("nan")
    return out


def false_positive_rate(scores, labels, threshold=0.5, vids=None) -> float:
    """FPR = FP / (FP + TN) over all frames labelled 0."""
    y, s = _concat(scores, labels, vids)
    neg = y == 0
    if not neg.any():
        raise ValueError("No frames labelled 0")
    return float((s[neg] >= threshold).mean())


def normal_video_fpr(scores, labels, video_class, threshold=0.5, normal="Normal") -> float:
    """FPR on Normal videos only (close to 'false alarms' at deployment)."""
    vids = [v for v in labels if video_class[v].startswith(normal)]
    return false_positive_rate(scores, labels, threshold, vids)


def roc_points(scores, labels, vids=None):
    """Return (fpr, tpr, thresholds) for the ROC plot in visualize.py."""
    y, s = _concat(scores, labels, vids)
    _check_two_classes(y)
    return roc_curve(y, s)


def fpr_at_tpr(scores, labels, tpr_target=0.9, vids=None) -> float:
    """Smallest FPR reaching TPR >= tpr_target."""
    fpr, tpr, _ = roc_points(scores, labels, vids)
    return float(fpr[np.searchsorted(tpr, tpr_target, side="left")])


def threshold_at_fpr(scores, labels, target_fpr=0.01, vids=None) -> float:
    """Lowest threshold such that FPR <= target_fpr (used by TV3 on the val set -> TV4)."""
    fpr, _, thr = roc_points(scores, labels, vids)
    idx = int(np.searchsorted(fpr, target_fpr, side="right") - 1)
    t = float(thr[max(idx, 0)])
    if not np.isfinite(t):  # the first roc_curve point can be inf
        _, s = _concat(scores, labels, vids)
        t = float(s.max()) + 1e-6
    return t


# --------------------------------------------------------------------------- #
# 14-class classification (video level)
# --------------------------------------------------------------------------- #
def multiclass_accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred have different lengths")
    return float((y_true == y_pred).mean())


# --------------------------------------------------------------------------- #
# Clip/segment scores -> per-frame scores
# --------------------------------------------------------------------------- #
def snippet_to_frame(snippet_scores, num_frames) -> np.ndarray:
    """MIL: spread segment scores evenly over the whole video (piecewise constant)."""
    snippet_scores = np.asarray(snippet_scores)
    idx = np.linspace(0, len(snippet_scores), num_frames, endpoint=False).astype(int)
    return snippet_scores[np.clip(idx, 0, len(snippet_scores) - 1)]


def clips_to_frame(clip_scores, num_frames, clip_len=16, stride=8, starts=None) -> np.ndarray:
    """Cls: a clip covers frames [start, start+clip_len). Frame score = mean of the clips covering it;
    frames covered by no clip take the nearest clip's score.
    starts=None -> clip k starts at k*stride; otherwise pass the real positions (e.g. ds.items of
    UCFCrimeClips, whose last clip is aligned to the video end)."""
    clip_scores = np.asarray(clip_scores, dtype=float)
    if starts is None:
        starts = [k * stride for k in range(len(clip_scores))]
    if len(starts) != len(clip_scores):
        raise ValueError(f"{len(clip_scores)} clip scores but {len(starts)} start positions")
    acc = np.zeros(num_frames)
    cnt = np.zeros(num_frames)
    for sc, a in zip(clip_scores, starts):
        if a >= num_frames:
            continue
        b = min(a + clip_len, num_frames)
        acc[a:b] += sc
        cnt[a:b] += 1
    out = np.empty(num_frames)
    covered = cnt > 0
    out[covered] = acc[covered] / cnt[covered]
    if not covered.all():
        if not covered.any():
            raise ValueError("No clip covers any frame")
        ci = np.flatnonzero(covered)
        miss = np.flatnonzero(~covered)
        out[miss] = out[ci[np.abs(miss[:, None] - ci[None, :]).argmin(axis=1)]]
    return out


# --------------------------------------------------------------------------- #
# Video level (cross-dataset, e.g. RWF-2000: only whole-clip labels)
# --------------------------------------------------------------------------- #
def video_scores(scores: dict, agg="max", k=3) -> dict:
    """Pool frame scores -> 1 score per video. agg: 'max' | 'topk_mean' | 'mean'."""
    out = {}
    for v, s in scores.items():
        s = np.asarray(s, dtype=float)
        if agg == "max":
            out[v] = float(s.max())
        elif agg == "mean":
            out[v] = float(s.mean())
        elif agg == "topk_mean":
            out[v] = float(np.sort(s)[-min(k, len(s)):].mean())
        else:
            raise ValueError(f"Invalid agg: {agg}")
    return out


def video_auc(scores: dict, video_labels: dict, agg="max", k=3) -> float:
    """Video-level AUC. video_labels: {video: 0/1}."""
    vs = video_scores(scores, agg, k)
    vids = sorted(video_labels)
    y = np.array([video_labels[v] for v in vids], dtype=int)
    _check_two_classes(y)
    return float(roc_auc_score(y, [vs[v] for v in vids]))
