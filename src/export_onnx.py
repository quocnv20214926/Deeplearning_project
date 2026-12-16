"""[Owner: TV4] Export backbone+head -> ONNX (FP32/FP16), quantize INT8 (onnxruntime.quantization).
Export and verify the M1/M4 checkpoints as ONNX FP32, FP16 and INT8.

Export one checkpoint, using the configured UCF-Crime split for calibration:
    python -m src.export_onnx --config configs/m4_x3d.yaml \
        --ckpt weights/x3d_s_cls.pt --mode cls

Export all existing M1/M4 cls/MIL checkpoints:
    python -m src.export_onnx --all

FP32 requires the maximum absolute output error to be < 1e-3. FP16 and INT8 use separately
configurable tolerances; the measured errors are written to the JSON report.
"""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from src.data.transforms import build_eval_transform
from src.utils.config import load_config
from src.utils.model_io import load_model

ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIGS = {
    "r2plus1d_18": "m1_r2plus1d.yaml",
    "x3d_s": "m4_x3d.yaml",
}
PRECISION_TOLERANCES = {
    "fp32": 1e-3,
    "fp16": 5e-2,
    "int8": 1e-1,
}
VALIDATION_SAMPLES = 8
MIL_LOGIT_EPSILON = 1e-6
MIL_LOGIT_MIN = math.log(MIL_LOGIT_EPSILON / (1.0 - MIL_LOGIT_EPSILON))
MIL_LOGIT_MAX = math.log((1.0 - MIL_LOGIT_EPSILON) / MIL_LOGIT_EPSILON)


def available_checkpoints(weights_dir):
    """Return all present M1/M4 classification and MIL checkpoints."""
    found = []
    for model_name, config_name in MODEL_CONFIGS.items():
        for mode in ("cls", "mil"):
            checkpoint = weights_dir / f"{model_name}_{mode}.pt"
            if checkpoint.is_file():
                found.append((ROOT / "configs" / config_name, checkpoint, mode))
    return found


def list_video_paths(path):
    if path is None:
        return []
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in {".avi", ".mkv", ".mov", ".mp4"}:
            raise ValueError(f"Unsupported calibration video type: {path}")
        return [path]
    if path.is_dir():
        videos = sorted(
            item
            for item in path.rglob("*")
            if item.suffix.lower() in {".avi", ".mkv", ".mov", ".mp4"}
        )
        if not videos:
            raise ValueError(f"No supported videos found under {path}")
        return videos
    raise FileNotFoundError(f"Calibration video path does not exist: {path}")


class VideoCalibrationReader:
    """Yield preprocessed snippets from representative calibration videos."""

    def __init__(self, path, cfg, input_name, max_samples=100, split="train"):
        self.cfg = cfg
        self.video_paths = list_video_paths(path)
        self.transform = build_eval_transform(cfg)
        self.frame_step = int(cfg["data"].get("frame_step", 10))
        self.clip_len = int(cfg["data"]["clip_len"])
        self.clip_stride = int(cfg["data"].get("clip_stride", self.clip_len))
        self.input_name = input_name
        self.max_samples = max_samples
        self.split = split
        self._samples = None
        if self.frame_step < 1 or self.clip_len < 1 or self.clip_stride < 1:
            raise ValueError("Calibration sampling settings must be positive")

    def _load_samples(self):
        if not self.video_paths:
            from src.data.ucf_crime import (
                UCFCrimeClips,
                build_store,
                read_split,
            )

            dataset = UCFCrimeClips(
                self.cfg,
                self.split,
                self.transform,
                store=build_store(self.cfg),
                videos=read_split(self.cfg, self.split),
                stride=self.clip_len,
                max_clips=1,
                jitter=False,
            )
            if len(dataset) == 0:
                raise ValueError(
                    f"No clips available for calibration split {self.split}"
                )
            sample_indices = np.linspace(
                0, len(dataset) - 1, min(self.max_samples, len(dataset))
            ).round().astype(int)
            self._samples = [
                dataset[int(index)][0].unsqueeze(0).numpy().astype(np.float32)
                for index in sample_indices
            ]
            return

        samples = []
        for path in self.video_paths:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                capture.release()
                raise OSError(f"Cannot open calibration video: {path}")

            sampled_frames = deque(maxlen=self.clip_len)
            sampled_count = 0
            frame_index = 0
            try:
                while len(samples) < self.max_samples:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if frame_index % self.frame_step == 0:
                        sampled_frames.append(
                            np.ascontiguousarray(frame[..., ::-1])
                        )
                        sampled_count += 1
                        if (
                            sampled_count >= self.clip_len
                            and (sampled_count - self.clip_len) % self.clip_stride == 0
                        ):
                            clip = np.stack(sampled_frames, axis=0)
                            tensor = self.transform(clip).unsqueeze(0)
                            samples.append(tensor.numpy().astype(np.float32))
                    frame_index += 1
            finally:
                capture.release()

            if len(samples) >= self.max_samples:
                break

        if not samples:
            raise ValueError(
                "Calibration videos did not contain a complete sampled clip"
            )
        self._samples = samples

    def get_next(self):
        if self._samples is None:
            self._load_samples()
        if not self._samples:
            return None
        return {self.input_name: self._samples.pop(0)}

    def rewind(self):
        self._samples = None


class ExportModel(torch.nn.Module):
    """Expose stable MIL logits while preserving the original model for scoring."""

    def __init__(self, model, mode):
        super().__init__()
        self.model = model
        self.mode = mode

    def forward(self, video):
        if self.mode == "cls":
            return self.model(video)
        features = self.model.backbone(video)
        logits = self.model.head.net[:-1](features[:, None, :]).reshape(-1)
        return torch.clamp(logits, min=MIL_LOGIT_MIN, max=MIL_LOGIT_MAX)


def make_validation_inputs(cfg, calibration_path=None, calibration_split="train"):
    reader = VideoCalibrationReader(
        calibration_path,
        cfg,
        "video",
        max_samples=VALIDATION_SAMPLES,
        split=calibration_split,
    )
    samples = []
    while True:
        item = reader.get_next()
        if item is None:
            break
        samples.append(item["video"])
    return samples


def output_error(expected, actual):
    if expected.shape != actual.shape:
        raise ValueError(
            f"Output shape mismatch: PyTorch {expected.shape}, ONNX {actual.shape}"
        )
    if not np.isfinite(actual).all():
        raise ValueError("ONNX output contains NaN or infinite values")
    return float(np.max(np.abs(expected - actual)))


def anomaly_scores(output, mode):
    if mode == "mil":
        clipped = np.clip(output, -80.0, 80.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    shifted = output - np.max(output, axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return 1.0 - probabilities[..., 0]


def compare_model_outputs(source_model, export_model, samples, mode):
    max_output_error = 0.0
    max_score_error = 0.0
    for sample in samples:
        tensor = torch.from_numpy(sample)
        with torch.inference_mode():
            source = source_model(tensor).float().numpy()
            exported = export_model(tensor).float().numpy()
        max_output_error = max(max_output_error, output_error(source, exported))
        max_score_error = max(
            max_score_error,
            output_error(
                anomaly_scores(source, mode),
                anomaly_scores(exported, mode),
            ),
        )
    return {
        "max_absolute_output_error": max_output_error,
        "max_absolute_anomaly_score_error": max_score_error,
    }


def validate_onnx(path, model, input_array, precision, mode, atol):
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    input_info = session.get_inputs()[0]
    model = model.cpu().eval()
    expected_dtype = np.float16 if "float16" in input_info.type else np.float32
    max_error = 0.0
    max_score_error = 0.0
    finite = True
    for sample in input_array:
        with torch.inference_mode():
            expected = model(torch.from_numpy(sample)).float().numpy()
        actual = session.run(
            None, {input_info.name: sample.astype(expected_dtype)}
        )[0].astype(np.float32)
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            finite = False
        else:
            max_error = max(max_error, output_error(expected, actual))
        expected_score = anomaly_scores(expected, mode)
        actual_score = anomaly_scores(actual, mode)
        if not np.isfinite(expected_score).all() or not np.isfinite(actual_score).all():
            finite = False
        else:
            max_score_error = max(
                max_score_error,
                output_error(expected_score, actual_score),
            )
    error = max_error if finite else None
    passed = finite and error is not None and error < atol
    return {
        "max_absolute_error": error,
        "max_anomaly_score_error": max_score_error,
        "tolerance": atol,
        "passed": passed,
        "finite_outputs": finite,
        "onnx_providers": session.get_providers(),
    }


def export_fp32(model, input_array, output_path):
    model = model.cpu().eval()
    dummy = torch.from_numpy(input_array)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["video"],
        output_names=["scores"],
        dynamic_axes={"video": {0: "batch"}, "scores": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def export_fp16(fp32_path, output_path):
    from onnxruntime.transformers.float16 import convert_float_to_float16
    import onnx

    graph = onnx.load(str(fp32_path))
    graph = convert_float_to_float16(
        graph,
        keep_io_types=True,
        op_block_list=["Softmax", "Sigmoid", "Log", "Div", "Clip"],
        node_block_list=[
            "/head/net/net.6/Sigmoid",
            "/head/Squeeze",
            "/Gather",
            "/Cast",
            "/Greater",
            "/Where",
            "/Less",
            "/Where_1",
            "/Sub",
            "/Div",
            "/Log",
        ],
    )
    onnx.save(graph, str(output_path))


def export_int8(fp32_path, output_path, calibration_reader):
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    quantize_static(
        str(fp32_path),
        str(output_path),
        calibration_reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
    )


def export_checkpoint(
    config_path,
    checkpoint,
    mode,
    output_dir,
    precisions,
    calibration_path,
    calibration_split,
    tolerances,
    device,
):
    cfg = load_config(config_path)
    source_model = load_model(cfg, mode, checkpoint, device).cpu().eval()
    export_model = ExportModel(source_model, mode).eval()
    samples = make_validation_inputs(cfg, calibration_path, calibration_split)
    sample = samples[0]
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(checkpoint).stem
    fp32_path = output_dir / f"{stem}_fp32.onnx"
    export_fp32(export_model, sample, fp32_path)

    report = {
        "checkpoint": str(checkpoint),
        "config": str(config_path),
        "mode": mode,
        "input_shape": list(sample.shape),
        "validation_samples": len(samples),
        "validation_reference": "export_wrapper",
        "source_model_comparison": compare_model_outputs(
            source_model, export_model, samples, mode
        ),
        "precisions": {},
    }
    report["precisions"]["fp32"] = validate_onnx(
        fp32_path, export_model, samples, "fp32", mode, tolerances["fp32"]
    )
    report["precisions"]["fp32"]["path"] = str(fp32_path)

    if "fp16" in precisions:
        fp16_path = output_dir / f"{stem}_fp16.onnx"
        export_fp16(fp32_path, fp16_path)
        report["precisions"]["fp16"] = validate_onnx(
            fp16_path, export_model, samples, "fp16", mode, tolerances["fp16"]
        )
        report["precisions"]["fp16"]["path"] = str(fp16_path)
        if not report["precisions"]["fp16"]["passed"]:
            print(
                f"WARNING: {stem} FP16 max absolute error "
                f"{report['precisions']['fp16']['max_absolute_error']!r} "
                f"exceeds {tolerances['fp16']:.6g}"
            )

    if "int8" in precisions:
        int8_path = output_dir / f"{stem}_int8.onnx"
        calibration_reader = VideoCalibrationReader(
            calibration_path, cfg, "video", split=calibration_split
        )
        export_int8(fp32_path, int8_path, calibration_reader)
        report["precisions"]["int8"] = validate_onnx(
            int8_path, export_model, samples, "int8", mode, tolerances["int8"]
        )
        report["precisions"]["int8"]["path"] = str(int8_path)
        if not report["precisions"]["int8"]["passed"]:
            print(
                f"WARNING: {stem} INT8 max absolute error "
                f"{report['precisions']['int8']['max_absolute_error']!r} "
                f"exceeds {tolerances['int8']:.6g}"
            )

    report_path = output_dir / f"{stem}_validation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Exported {stem}: {report_path}")
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Export all available M1/M4 checkpoints")
    group.add_argument("--ckpt", help="Single trained checkpoint")
    parser.add_argument("--config", help="Config for --ckpt")
    parser.add_argument("--mode", choices=("cls", "mil"), help="Mode for --ckpt")
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "int8", "all"),
        default="all",
    )
    parser.add_argument(
        "--calibration-video",
        help="Optional video file/folder; default uses the configured UCF-Crime split",
    )
    parser.add_argument(
        "--calibration-split",
        choices=("train", "val", "test"),
        default="train",
        help="UCF-Crime split used for INT8 calibration and output validation",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "weights" / "onnx")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp16-atol", type=float, default=PRECISION_TOLERANCES["fp16"])
    parser.add_argument("--int8-atol", type=float, default=PRECISION_TOLERANCES["int8"])
    parser.add_argument("--fp32-atol", type=float, default=PRECISION_TOLERANCES["fp32"])
    args = parser.parse_args()

    if args.ckpt and (not args.config or not args.mode):
        parser.error("--config and --mode are required with --ckpt")
    for name in ("fp32_atol", "fp16_atol", "int8_atol"):
        if getattr(args, name) <= 0 or not math.isfinite(getattr(args, name)):
            parser.error(f"--{name.replace('_', '-')} must be a positive finite number")
    if args.ckpt and not Path(args.ckpt).is_file():
        parser.error(f"Checkpoint not found: {args.ckpt}")
    if args.config and not Path(args.config).is_file():
        parser.error(f"Config not found: {args.config}")
    if args.calibration_video:
        try:
            list_video_paths(args.calibration_video)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
    return parser, args


def main():
    parser, args = parse_args()
    if args.ckpt:
        jobs = [(Path(args.config), Path(args.ckpt), args.mode)]
    else:
        jobs = available_checkpoints(ROOT / "weights")
        if not jobs:
            parser.error("No M1/M4 cls or MIL checkpoints found in weights/")
        print(f"Found {len(jobs)} checkpoint(s) for export")

    precisions = (
        {"fp32", "fp16", "int8"}
        if args.precision == "all"
        else {args.precision}
    )
    tolerances = {
        "fp32": args.fp32_atol,
        "fp16": args.fp16_atol,
        "int8": args.int8_atol,
    }
    failed = []
    for config_path, checkpoint, mode in jobs:
        report = export_checkpoint(
            config_path,
            checkpoint,
            mode,
            args.output_dir,
            precisions,
            args.calibration_video,
            args.calibration_split,
            tolerances,
            args.device,
        )
        failed.extend(
            f"{Path(checkpoint).stem} {precision}"
            for precision in precisions
            if not report["precisions"][precision]["passed"]
        )
    if failed:
        print(f"ERROR: ONNX validation failed for: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
