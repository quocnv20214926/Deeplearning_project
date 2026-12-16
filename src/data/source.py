"""[Owner: TV1] Read Kaggle images from the zip file or an extracted folder, and a per-video frame store.

- FrameSource: read PNG files by their path inside the zip/folder (no need to extract 1.38 million files).
- build_frame_index: one row per frame (split, label, class_id, video, frame_idx, pos, path).
- VideoStore: get a video's frames by position -> uint8 (n, H, W, 3); reads packed .npy files
    (fast, needs ~16 GB) or decodes PNGs directly (no extra disk space, used on Kaggle).
"""
import io
import re
import threading
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .constants import CLASS_TO_ID

# e.g. Train/Abuse/Abuse001_x264_120.png -> video "Abuse001_x264", original frame 120
_FRAME_RE = re.compile(r"(?P<split>Train|Test)/(?P<label>[^/]+)/(?P<video>[^/]+)_(?P<frame_idx>\d+)\.png$")
# opening the zip reads ~1.4 million entries (~20 s, ~0.7 GB RAM): threads share one handle
_ZIP_LOCK = threading.Lock()


class FrameSource:
    """Read files from a zip or a folder. The zip is opened lazily and is not pickled, so the object
    can be sent to DataLoader workers (each worker opens its own handle)."""

    def __init__(self, root):
        self.root = Path(root)
        self.is_zip = self.root.is_file()
        self._zip = None

    def __getstate__(self):
        return {**self.__dict__, "_zip": None}

    def _open_zip(self):
        if self._zip is None:
            with _ZIP_LOCK:
                if self._zip is None:
                    self._zip = zipfile.ZipFile(self.root)
        return self._zip

    def names(self):
        if self.is_zip:
            return [n for n in self._open_zip().namelist() if n.endswith(".png")]
        return [p.relative_to(self.root).as_posix() for p in self.root.rglob("*.png")]

    def read(self, name):
        if self.is_zip:
            return self._open_zip().read(name)  # zipfile checks the CRC-32 when the whole file is read
        return (self.root / name).read_bytes()

    def read_image(self, name):
        return np.asarray(Image.open(io.BytesIO(self.read(name))).convert("RGB"))


def build_frame_index(source):
    """One row per frame. `frame_idx` is the frame number in the original video (a multiple of 10);
    `pos` is the frame position in the video after sorting (= row in the .npy file).

    Sort by frame_idx NUMERICALLY: in the zip the order is _0, _10, _100, _1000... (as strings).
    """
    rows, skipped = [], []
    for name in source.names():
        m = _FRAME_RE.search(name)
        if m is None or m["label"] not in CLASS_TO_ID:
            skipped.append(name)
            continue
        rows.append((m["split"], m["label"], m["video"], int(m["frame_idx"]), name))
    df = pd.DataFrame(rows, columns=["split", "label", "video", "frame_idx", "path"])
    df["class_id"] = df["label"].map(CLASS_TO_ID)
    df = df.sort_values(["split", "label", "video", "frame_idx"], ignore_index=True)
    df["pos"] = df.groupby(["split", "video"]).cumcount()
    return df[["split", "label", "class_id", "video", "frame_idx", "pos", "path"]], skipped


@lru_cache(maxsize=512)
def _open_packed(path):
    return np.load(path, mmap_mode="r")


class VideoStore:
    """A video's frames by position, as uint8 (n, H, W, 3) RGB.

    By default reads `packed_dir/<Train|Test>/<video>.npy` (memory-mapped: only the needed frames are read).
    Pass `raw` (Kaggle zip/folder) and `frame_index` to decode PNGs directly.
    """

    def __init__(self, packed_dir=None, raw=None, frame_index=None):
        self.packed_dir = Path(packed_dir) if packed_dir else None
        self.source = None
        if raw is not None:
            self.source = FrameSource(raw)
            index = pd.read_csv(frame_index, usecols=["split", "video", "frame_idx", "pos", "path"])
            self._videos = {}
            for (split, video), g in index.groupby(["split", "video"], sort=False):
                g = g.sort_values("pos")
                first = g.iloc[0]
                prefix = first["path"][: -len(f"{video}_{first['frame_idx']}.png")]
                # compact record per video: path prefix + frame numbers (int32)
                self._videos[(split, video)] = (prefix, g["frame_idx"].to_numpy(np.int32))

    def _packed(self, split, video):
        return _open_packed(str(self.packed_dir / split / f"{video}.npy"))

    def length(self, split, video):
        if self.source is None:
            return len(self._packed(split, video))
        return len(self._videos[(split, video)][1])

    def frames(self, split, video, pos):
        if self.source is None:
            return np.ascontiguousarray(self._packed(split, video)[pos])
        prefix, frame_idx = self._videos[(split, video)]
        return np.stack([self.source.read_image(f"{prefix}{video}_{frame_idx[p]}.png") for p in pos])
