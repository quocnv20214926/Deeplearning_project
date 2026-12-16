"""[Owner: TV1] Clip dataset for classification mode (cls) + shared path and clip utilities.

    ds = UCFCrimeClips(cfg, "train", build_train_transform(cfg))
    clip, class_id, binary = ds[0]          # clip: (3, T, H, W) float32
    loader = DataLoader(ds, batch_size=16, sampler=make_balanced_sampler(ds), num_workers=4)

How clips are generated (configured in `configs/base.yaml`, section `data`):
- train/val: windows of `clip_len` frames, step `clip_stride` for anomalous videos and `normal_clip_stride`
    for Normal videos; at most `max_clips_per_video` clips/video, spread evenly over time (some
    Normal videos are up to 9 hours long). Clip label = video label (weak label).
- test: step `test_clip_stride` (default = clip_len), no clip limit -> covers every frame.
- There is always one clip aligned to the end of the video; videos shorter than clip_len repeat the last frame.
`ds.items[i] = (video, start, class_id)` tells where clip i comes from (to map scores back to frames).
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .constants import CLASS_TO_ID, NORMAL
from .source import VideoStore

ROOT = Path(__file__).resolve().parents[2]
FOLDER = {"train": "Train", "val": "Train", "test": "Test"}  # Kaggle folder holding each split


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def data_paths(cfg):
    d = cfg["data"]
    split_dir = resolve(d["split_dir"])
    processed = split_dir.parent
    return {
        "frames_root": resolve(d["frames_root"]),
        "temporal_ann": resolve(d["temporal_ann"]),
        "split_dir": split_dir,
        "processed": processed,
        "packed_dir": resolve(d.get("packed_dir", processed / "frames")),
        "frame_index": processed / "frames_index.csv",
        "videos": processed / "videos.csv",
        "test_labels": split_dir / "test_frame_labels.npz",  # read here by src/evaluate.py (TV2)
    }


def find_raw(cfg):
    """frames_root if it exists, otherwise the Kaggle zip file in data/raw/ (no need to extract)."""
    root = data_paths(cfg)["frames_root"]
    if root.exists():
        return root
    zips = sorted(root.parent.glob("*.zip"))
    if zips:
        return zips[0]
    raise FileNotFoundError(f"Kaggle data not found at {root} or {root.parent}/*.zip")


def read_split(cfg, split):
    """splits/<split>.txt -> list[(video, class_name, n_frames)]."""
    lines = (data_paths(cfg)["split_dir"] / f"{split}.txt").read_text(encoding="utf-8").split("\n")
    return [(v, c, int(n)) for v, c, n in (line.split() for line in lines if line.strip())]


def build_store(cfg):
    """Use packed frames (.npy) if available, otherwise read PNGs directly."""
    p = data_paths(cfg)
    if any(p["packed_dir"].glob("*/*.npy")):
        return VideoStore(p["packed_dir"])
    return VideoStore(raw=find_raw(cfg), frame_index=p["frame_index"])


def clip_starts(n_frames, clip_len, stride, max_clips=None):
    """Start positions of the clips in a video with n_frames frames."""
    last = max(n_frames - clip_len, 0)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)  # always cover up to the end of the video
    if max_clips and len(starts) > max_clips:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_clips).round().astype(int)]
    return starts


def split_clip_params(cfg, split):
    """(anomaly stride, Normal stride, max clips/video) for a split."""
    d = cfg["data"]
    if split == "test":
        s = d.get("test_clip_stride", d["clip_len"])
        return s, s, None
    return d["clip_stride"], d.get("normal_clip_stride", d["clip_stride"]), d.get("max_clips_per_video")


def load_video(cfg, split, video, store=None):
    """All frames of a video: uint8 (N, 64, 64, 3) RGB. Pass each clip through
    transforms.build_eval_transform(cfg) for preprocessing identical to training."""
    store = store or build_store(cfg)
    folder = FOLDER[split]
    return store.frames(folder, video, np.arange(store.length(folder, video)))


class UCFCrimeClips(Dataset):
    """Override parameters (defaults come from configs/base.yaml):
    - videos: only use these videos, list[(video, class_name, n_frames)] as returned by read_split
    - stride: one sliding step for all videos; max_clips: clip limit per video (0 = unlimited)
    - jitter: random shift of the clip position (by default only enabled for the "train" split)
    Feature extraction for MIL: UCFCrimeClips(cfg, split, build_eval_transform(cfg), stride=clip_len,
    max_clips=0, jitter=False) -> every non-overlapping clip of each video, in temporal order.
    """

    def __init__(self, cfg, split="train", transform=None, store=None, videos=None, stride=None, max_clips=None,
                 jitter=None):
        self.cfg, self.split, self.transform = cfg, split, transform
        self.clip_len = cfg["data"]["clip_len"]
        self.folder = FOLDER[split]
        self.store = store or build_store(cfg)
        # random shift of the start position during training (temporal augmentation)
        jitter = split == "train" if jitter is None else jitter
        self.max_shift = cfg["data"]["clip_stride"] // 2 if jitter else 0
        anomaly_stride, normal_stride, cap = split_clip_params(cfg, split)
        if stride:
            anomaly_stride = normal_stride = stride
        max_clips = cap if max_clips is None else max_clips
        self.items = []  # list[(video, start, class_id)]
        for video, label, n in videos or read_split(cfg, split):
            s = normal_stride if label == NORMAL else anomaly_stride
            self.items += [(video, st, CLASS_TO_ID[label]) for st in clip_starts(n, self.clip_len, s, max_clips)]

    def __len__(self):
        return len(self.items)

    def frame_positions(self, i, shift=0):
        """Frame positions of clip i (clamped to the video: short videos repeat the last frame)."""
        video, start, _ = self.items[i]
        n = self.store.length(self.folder, video)
        return np.clip(np.arange(start + shift, start + shift + self.clip_len), 0, n - 1)

    def __getitem__(self, i):
        video, _, class_id = self.items[i]
        shift = np.random.randint(-self.max_shift, self.max_shift + 1) if self.max_shift else 0
        frames = self.store.frames(self.folder, video, self.frame_positions(i, shift))  # (T, H, W, 3) uint8
        clip = self.transform(frames) if self.transform else torch.from_numpy(frames)
        return clip, class_id, int(class_id > 0)

    @property
    def binary_labels(self):
        return np.array([int(c > 0) for _, _, c in self.items])


def make_balanced_sampler(dataset, num_samples=None):
    """WeightedRandomSampler drawing Normal and Anomaly clips with equal probability (instead of shuffle)."""
    y = dataset.binary_labels
    weights = 1.0 / np.bincount(y, minlength=2)[y]
    return WeightedRandomSampler(torch.tensor(weights), num_samples or len(y), replacement=True)
