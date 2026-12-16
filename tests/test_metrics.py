import numpy as np
import pytest

from src.utils import metrics as M


def _toy(perfect=True, seed=0):
    rng = np.random.default_rng(seed)
    labels, scores, cls = {}, {}, {}
    for i, c in enumerate(["Abuse", "Arson", "Normal", "Normal"]):
        v = f"v{i}"
        y = np.zeros(100, int)
        if c != "Normal":
            y[30:60] = 1
        labels[v] = y
        scores[v] = (y * 0.8 + 0.1) if perfect else rng.random(100)
        cls[v] = c
    return scores, labels, cls


def test_perfect_auc():
    s, l, _ = _toy()
    assert M.frame_auc(s, l) == 1.0


def test_inverted_auc():
    s, l, _ = _toy()
    assert M.frame_auc({k: 1 - v for k, v in s.items()}, l) == 0.0


def test_random_auc_near_half():
    s, l, _ = _toy(perfect=False)
    assert abs(M.frame_auc(s, l) - 0.5) < 0.1


def test_length_mismatch_raises():
    s, l, _ = _toy()
    s["v0"] = s["v0"][:-1]
    with pytest.raises(ValueError):
        M.frame_auc(s, l)


def test_per_class_excludes_normal():
    s, l, c = _toy()
    out = M.per_class_auc(s, l, c)
    assert set(out) == {"Abuse", "Arson"} and all(v == 1.0 for v in out.values())


def test_per_class_ignores_classes_not_in_labels():
    s, l, c = _toy()
    c["extra_train_video"] = "Robbery"  # not in labels
    assert "Robbery" not in M.per_class_auc(s, l, c)


def test_fpr_and_fpr_at_tpr_perfect():
    s, l, c = _toy()
    assert M.false_positive_rate(s, l, 0.5) == 0.0
    assert M.normal_video_fpr(s, l, c, 0.5) == 0.0
    assert M.fpr_at_tpr(s, l, 0.9) == 0.0


def test_fpr_all_alarm():
    s, l, _ = _toy()
    assert M.false_positive_rate(s, l, 0.0) == 1.0


def test_threshold_at_fpr_respects_target():
    s, l, _ = _toy(perfect=False)
    t = M.threshold_at_fpr(s, l, 0.05)
    assert M.false_positive_rate(s, l, t) <= 0.05


def test_bootstrap_with_repeated_videos():
    s, l, _ = _toy()
    assert M.frame_auc(s, l, vids=["v0", "v0", "v2", "v3"]) == 1.0


def test_multiclass_accuracy():
    assert M.multiclass_accuracy([0, 1, 2, 2], [0, 1, 1, 2]) == 0.75


def test_snippet_to_frame_length_and_values():
    out = M.snippet_to_frame([0.1, 0.9], 10)
    assert len(out) == 10 and out[0] == 0.1 and out[-1] == 0.9


def test_clips_to_frame_length_and_overlap():
    out = M.clips_to_frame([0.0, 1.0], num_frames=24, clip_len=16, stride=8)
    assert len(out) == 24
    assert out[0] == 0.0 and out[12] == 0.5 and out[23] == 1.0


def test_clips_to_frame_tail_filled():
    out = M.clips_to_frame([0.2], num_frames=20, clip_len=16, stride=8)
    assert len(out) == 20 and np.all(out == 0.2)


def test_video_auc_perfect_and_aggregations():
    scores = {"a": np.array([0.1, 0.9, 0.2]), "b": np.array([0.1, 0.2, 0.1]),
              "c": np.array([0.2, 0.8]), "d": np.array([0.3, 0.1])}
    vl = {"a": 1, "b": 0, "c": 1, "d": 0}
    assert M.video_auc(scores, vl, "max") == 1.0
    assert M.video_auc(scores, vl, "topk_mean", k=2) == 1.0
    assert M.video_scores(scores, "max")["a"] == 0.9
    assert abs(M.video_scores(scores, "mean")["b"] - (0.4 / 3)) < 1e-9


def _ref_clip_starts(n_frames, clip_len, stride):
    """Copy of TV1's clip_starts logic (src/data/ucf_crime.py) for an integration check."""
    last = max(n_frames - clip_len, 0)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def test_clips_to_frame_with_explicit_starts_covers_every_frame():
    for n in (5, 16, 17, 53, 100):
        starts = _ref_clip_starts(n, 16, 16)               # default test_clip_stride = clip_len
        out = M.clips_to_frame(np.linspace(0.1, 0.9, len(starts)), n, 16, starts=starts)
        assert len(out) == n and np.isfinite(out).all()


def test_clips_to_frame_last_clip_overlap_is_averaged():
    out = M.clips_to_frame([0.0, 1.0], 20, 16, starts=[0, 4])   # frames 4..15 are covered by both clips
    assert out[0] == 0.0 and out[10] == 0.5 and out[19] == 1.0


def test_clips_to_frame_start_count_mismatch_raises():
    with pytest.raises(ValueError):
        M.clips_to_frame([0.1, 0.2], 20, 16, starts=[0])
