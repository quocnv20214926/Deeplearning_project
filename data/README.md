# Data — [Owner: TV1]

Only `annotations/` and `processed/splits/` are committed (fixed splits for the whole team). Everyone creates the rest locally.
```
data/
├── raw/ucf-crime-dataset.zip            # Kaggle odins0n (64x64, 1/10 frames) — keep the zip, no need to extract
│   (or raw/ucf_crime/{Train,Test}/<Class>/<Video>_<frame>.png if extracted)
├── annotations/Temporal_Anomaly_Annotation_for_Testing_Videos.txt   # test temporal labels (UCF-Crime authors)
├── processed/
│   ├── splits/{train,val,test}.txt      # "<video> <class> <n_frames>"            ← in git
│   ├── splits/test_frame_labels.npz     # {video: 0/1 label per test image}      ← in git
│   ├── frames_index.csv                 # one row per image: split, label, class_id, video, frame_idx, pos, path
│   ├── videos.csv                       # one row per video: n_frames, first/last_frame, n_missing, subset
│   └── frames/{Train,Test}/<video>.npy  # uint8 (N, 64, 64, 3), ~16 GB — optional, ~2x faster than PNG
├── features/<model>/<split>/<video>.npy # for MIL mode (TV3)
└── external/rwf2000/                    # cross-dataset (TV2)
```

## Preparation (run once per person)
```bash
kaggle datasets download -d odins0n/ucf-crime-dataset -p data/raw     # 11.8 GB
python scripts/prepare_data.py              # annotations -> index -> pack -> splits
python scripts/prepare_data.py --no-pack    # without ~16 GB free: the dataset reads PNGs straight from the zip
python scripts/prepare_data.py --steps eda  # EDA tables + figures -> results/tables/eda, results/figures/eda
```
The `splits` step is deterministic (seed 42), so it recreates exactly the files in git.
On **Kaggle**, reading the mounted dataset under `/kaggle/input` is slow (~100 images/s); download the zip to local disk
instead and point `data.frames_root` at it (see [docs/kaggle.md](../docs/kaggle.md)):
```bash
!kaggle datasets download -d odins0n/ucf-crime-dataset -p /tmp/ucf
!CFG_OVERRIDES="data.frames_root=/tmp/ucf/ucf-crime-dataset.zip" python scripts/prepare_data.py --steps index --force-index
```

## Prepared data (protocol `configs/base.yaml`)
| Split | Videos (Normal / anomalous) | Images | 16-frame clips | Anomalous clips |
|---|---|---|---|---|
| train | 1,449 (720 / 729) | 1,177,438 | 40,592 | 57.1% |
| val | 161 (80 / 81) | 88,907 | 4,397 | 58.9% |
| test | 290 (150 / 140) | 111,308 | 7,089 | 41.8% |

- Val = 10% of the Train videos of **each class** (seed 42), split by video so no frames leak between train and val.
- Test: 290/290 videos have temporal labels; 8,548/111,308 images (7.68%) are anomalous. Image *k* of a video ↔ original
  frame *10k* (checked: every video starts at frame 0 with no missing frames).
- Train/val clips: stride 8 (anomalous) / 16 (Normal), at most 64 clips/video; test clips: stride 16, covering every frame.
  Train clip label = video label (**weak label**: only ~18% of the frames in anomalous videos are actually anomalous → use MIL).

## ⚠ Order of the 14 classes (ClsHead output index)
`src/data/constants.py: CLASSES` — **NormalVideos = 0**, then Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting,
RoadAccidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism (1–13). The dataset returns `class_id` in this order, so
the anomaly score `1 - softmax[normal]` and the 14-class accuracy must use exactly `CLASSES` (do NOT re-sort alphabetically).

## Usage in code
**Training (TV3, everyone):**
```python
from torch.utils.data import DataLoader
from src.data.ucf_crime import UCFCrimeClips, make_balanced_sampler
from src.data.transforms import build_train_transform, build_eval_transform

ds = UCFCrimeClips(cfg, "train", build_train_transform(cfg))      # -> clip (3,16,112,112), class_id, binary
dl = DataLoader(ds, batch_size=16, sampler=make_balanced_sampler(ds), num_workers=4)
val = UCFCrimeClips(cfg, "val", build_eval_transform(cfg))        # ds.items[i] = (video, start, class_id)
```
**Feature extraction for MIL (TV3):** every non-overlapping clip of each video, in temporal order, no augmentation:
```python
ds = UCFCrimeClips(cfg, split, build_eval_transform(cfg), stride=cfg["data"]["clip_len"], max_clips=0, jitter=False)
# group features by ds.items[i][0] (video name) -> data/features/<model>/<split>/<video>.npy
```
**Evaluation (TV2)** — replacement for `list_test_videos` / `load_frames_u8` in `src/evaluate.py`:
```python
from src.data.ucf_crime import read_split, load_video, build_store
from src.data.transforms import build_eval_transform
store, tf = build_store(cfg), build_eval_transform(cfg)
labels = np.load("data/processed/splits/test_frame_labels.npz")    # labels[video] -> 0/1 per image
for video, cls, n in read_split(cfg, "test"):                      # 290 videos, cls = class name
    frames = load_video(cfg, "test", video, store)                 # uint8 (n, 64, 64, 3) RGB
    clip = tf(frames[pos])                                         # pos: 16 frame indices -> (3,16,112,112)
```
Or use `UCFCrimeClips(cfg, "test", tf, videos=[(video, cls, n)], stride=s)` directly with a DataLoader;
`ds.items` gives each clip's start position (plus one extra clip aligned to the end of the video).
**App (TV4):** OpenCV frames are BGR → `build_eval_transform(cfg)(frames[..., ::-1])` with `frames` (T, H, W, 3) uint8;
the transform downsizes to 64×64 and upsizes to 112×112 exactly as in training.

## Notes
- On Windows, when VRAM runs out CUDA spills into system RAM instead of raising an error (training becomes tens of times
  slower): set `torch.cuda.set_per_process_memory_fraction(0.9)` to get an `OutOfMemoryError` immediately.
- TV1 data and model tests: `pytest tests/test_tv1_data.py tests/test_tv1_models.py`
  (`RUN_SLOW=1` to download pretrained weights and try training on a GPU).
