from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from src import export_onnx as exporter
from src.export_onnx import (
    ExportModel,
    MIL_LOGIT_MAX,
    VideoCalibrationReader,
    available_checkpoints,
    anomaly_scores,
    compare_model_outputs,
    output_error,
)


def test_output_error_reports_maximum_absolute_difference():
    actual = np.asarray([[1.0, 2.0]], dtype=np.float32)
    expected = np.asarray([[1.0001, 1.98]], dtype=np.float32)

    assert output_error(expected, actual) == pytest.approx(0.02, abs=1e-6)


def test_output_error_rejects_mismatched_shapes_and_non_finite_output():
    with pytest.raises(ValueError, match="shape mismatch"):
        output_error(np.zeros((1, 2)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="NaN or infinite"):
        output_error(np.zeros((1, 2)), np.asarray([[np.nan, 0.0]]))


def test_anomaly_score_conversion_matches_cls_and_mil_contracts():
    cls_scores = anomaly_scores(np.asarray([[2.0, 0.0]]), "cls")
    mil_scores = anomaly_scores(np.asarray([0.0]), "mil")

    assert cls_scores[0] == pytest.approx(1.0 - 1.0 / (1.0 + np.exp(-2.0)))
    assert mil_scores[0] == pytest.approx(0.5)


def test_export_wrapper_keeps_mil_scores_while_reporting_raw_logit_delta():
    class ToyMIL(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Identity()
            self.head = nn.Module()
            self.head.net = nn.Sequential(nn.Identity(), nn.Sigmoid())

        def forward(self, inputs):
            features = self.backbone(inputs)
            probabilities = self.head.net(
                features[:, None, :]
            ).squeeze(-1)[:, 0]
            return torch.logit(probabilities.float(), eps=1e-6)

    model = ToyMIL()
    export_model = ExportModel(model, "mil")
    inputs = torch.tensor([[100.0], [-100.0], [2.0]])
    source_logits = model(inputs)
    stable_logits = export_model(inputs)

    assert torch.isfinite(stable_logits).all()
    assert stable_logits.max().item() <= MIL_LOGIT_MAX + 1e-6
    assert torch.allclose(
        torch.sigmoid(stable_logits), torch.sigmoid(source_logits), atol=1e-6
    )
    comparison = compare_model_outputs(
        model, export_model, [inputs.numpy().astype(np.float32)], "mil"
    )
    assert comparison["max_absolute_output_error"] > 1e-3
    assert comparison["max_absolute_anomaly_score_error"] < 1e-6


def test_export_checkpoint_validates_precisions_against_export_wrapper(
    tmp_path, monkeypatch
):
    source_model = nn.Identity()
    exported_models = []
    validated_models = []

    monkeypatch.setattr(
        exporter, "load_config", lambda _path: {"data": {"input_size": 8, "clip_len": 1}}
    )
    monkeypatch.setattr(exporter, "load_model", lambda *_args: source_model)
    monkeypatch.setattr(
        exporter, "make_validation_inputs", lambda *_args: [np.zeros((1, 1))]
    )
    monkeypatch.setattr(
        exporter,
        "compare_model_outputs",
        lambda *_args: {
            "max_absolute_output_error": 0.0,
            "max_absolute_anomaly_score_error": 0.0,
        },
    )
    monkeypatch.setattr(
        exporter,
        "export_fp32",
        lambda model, _sample, _path: exported_models.append(model),
    )
    monkeypatch.setattr(exporter, "export_fp16", lambda *_args: None)
    monkeypatch.setattr(exporter, "export_int8", lambda *_args: None)
    def validate(_path, model, *_args):
        validated_models.append(model)
        return {"passed": True, "max_absolute_error": 0.0}

    monkeypatch.setattr(exporter, "validate_onnx", validate)

    exporter.export_checkpoint(
        tmp_path / "config.yaml",
        tmp_path / "model.pt",
        "mil",
        tmp_path / "exports",
        {"fp32", "fp16", "int8"},
        None,
        "train",
        {"fp32": 1e-3, "fp16": 0.05, "int8": 0.1},
        "cpu",
    )

    assert len(exported_models) == 1
    assert isinstance(exported_models[0], ExportModel)
    assert exported_models[0].model is source_model
    assert validated_models == exported_models * 3


def test_export_cli_returns_failure_when_requested_parity_check_fails(
    tmp_path, monkeypatch
):
    args = SimpleNamespace(
        ckpt=None,
        precision="int8",
        fp32_atol=1e-3,
        fp16_atol=0.05,
        int8_atol=0.1,
        calibration_video=None,
        calibration_split="train",
        output_dir=tmp_path,
        device="cpu",
    )
    monkeypatch.setattr(exporter, "parse_args", lambda: (None, args))
    monkeypatch.setattr(
        exporter,
        "available_checkpoints",
        lambda _path: [(tmp_path / "config.yaml", tmp_path / "model.pt", "cls")],
    )
    monkeypatch.setattr(
        exporter,
        "export_checkpoint",
        lambda *_args: {"precisions": {"int8": {"passed": False}}},
    )

    assert exporter.main() == 1


def test_available_checkpoints_includes_only_existing_supported_modes(tmp_path):
    (tmp_path / "r2plus1d_18_cls.pt").touch()
    (tmp_path / "x3d_s_mil.pt").touch()
    (tmp_path / "unknown_cls.pt").touch()

    jobs = available_checkpoints(tmp_path)

    assert [(checkpoint.name, mode) for _, checkpoint, mode in jobs] == [
        ("r2plus1d_18_cls.pt", "cls"),
        ("x3d_s_mil.pt", "mil"),
    ]


def test_calibration_reader_uses_shared_eval_transform(tmp_path, monkeypatch):
    class FakeCapture:
        def __init__(self, _path):
            self.frames = [
                np.full((8, 8, 3), index * 10, dtype=np.uint8)
                for index in range(4)
            ]

        def isOpened(self):
            return True

        def read(self):
            if not self.frames:
                return False, None
            return True, self.frames.pop(0)

        def release(self):
            pass

    monkeypatch.setattr("src.export_onnx.cv2.VideoCapture", FakeCapture)
    calibration_video = tmp_path / "calibration.mp4"
    calibration_video.touch()
    reader = VideoCalibrationReader(
        calibration_video,
        {
            "data": {
                "frame_step": 1,
                "clip_len": 2,
                "clip_stride": 1,
                "input_size": 8,
            }
        },
        "video",
        max_samples=2,
    )

    first = reader.get_next()
    second = reader.get_next()

    assert first["video"].shape == (1, 3, 2, 8, 8)
    assert second["video"].shape == (1, 3, 2, 8, 8)
    assert reader.get_next() is None
