from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.alerts import threshold_alerts

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_threshold_alerts_selects_rows_at_or_above_threshold():
    scores = pd.DataFrame(
        {"timestamp_seconds": [0.0, 1.0, 2.0], "score": [0.2, 0.7, 0.9]}
    )

    events = threshold_alerts(scores, 0.7)

    assert events["timestamp_seconds"].tolist() == [1.0, 2.0]
    assert scores["score"].tolist() == [0.2, 0.7, 0.9]


@pytest.mark.parametrize("threshold", [-0.01, 1.01])
def test_threshold_alerts_rejects_out_of_range_threshold(threshold):
    with pytest.raises(ValueError, match="between 0 and 1"):
        threshold_alerts(pd.DataFrame({"score": [0.5]}), threshold)


def test_upload_control_tracks_selected_input_type():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=10)

    assert len(app.get("file_uploader")) == 1

    app.selectbox[0].set_value("Webcam").run(timeout=10)
    assert len(app.get("file_uploader")) == 0
    assert len(app.get("text_input")) == 0

    app.selectbox[0].set_value("RTSP").run(timeout=10)
    assert len(app.get("file_uploader")) == 0
    assert len(app.get("text_input")) == 1

    app.selectbox[0].set_value("Upload Video").run(timeout=10)
    assert len(app.get("file_uploader")) == 1
    assert len(app.get("text_input")) == 0


def test_system_information_tracks_model_without_checkpoint_mode():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=10)

    app.selectbox[1].set_value("M1 R(2+1)D-18").run(timeout=10)

    markdown = [element.value for element in app.get("markdown")]
    assert "Model: M1 R(2+1)D-18" in markdown
    assert any(
        value.startswith("Checkpoint: ")
        and value.endswith("r2plus1d_18_mil.pt")
        for value in markdown
    )
    assert not any("Checkpoint mode:" in value for value in markdown)


def test_all_mil_models_and_recommended_defaults_are_available():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=10)

    model_selector = app.selectbox[1]
    assert model_selector.options == [
        "M1 R(2+1)D-18",
        "M2 I3D-R50",
        "M3 Swin3D-T",
        "M4 X3D-S",
        "B0 MobileNet-GRU",
    ]
    assert app.slider[0].value == pytest.approx(0.053934)
    assert app.slider[1].value == 3

    model_selector.set_value("M2 I3D-R50").run(timeout=10)
    assert app.slider[0].value == pytest.approx(0.840628)
    assert app.slider[1].value == 3
    assert any(
        "Recommended threshold: 0.840628" in element.value
        for element in app.get("caption")
    )
    for label, expected_threshold in (
        ("M3 Swin3D-T", 0.853805),
        ("M4 X3D-S", 0.022534),
        ("B0 MobileNet-GRU", 0.690165),
    ):
        model_selector.set_value(label).run(timeout=10)
        assert app.slider[0].value == pytest.approx(expected_threshold)
        assert app.slider[1].value == 3


def test_device_selector_reflects_selected_compute_device():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=10)

    device_widget = app.selectbox[2]
    device_widget.set_value("CPU").run(timeout=10)

    markdown = [element.value for element in app.get("markdown")]
    assert "Device: cpu" in markdown


def test_threshold_updates_active_alert_recorder():
    class FakeRecorder:
        threshold = None

        def set_threshold(self, value):
            self.threshold = value

    app = AppTest.from_file(str(APP_PATH)).run(timeout=10)
    recorder = FakeRecorder()
    app.session_state["event_recorder"] = recorder
    app.slider[0].set_value(0.73).run(timeout=10)

    assert recorder.threshold == 0.73


def test_removed_alert_buffer_and_snapshot_copy():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=10)
    rendered_text = " ".join(
        str(element.value)
        for element_type in ("markdown", "caption", "info", "subheader", "warning")
        for element in app.get(element_type)
    )

    assert "Latest event snapshot" not in rendered_text
    assert "Events trigger after" not in rendered_text
    assert "Event frame buffer" not in rendered_text
    assert "Anomaly event is active" not in rendered_text


def test_alert_row_buttons_select_and_render_media(tmp_path, monkeypatch):
    snapshot_path = tmp_path / "snapshot.jpg"
    clip_path = tmp_path / "clip.webm"
    assert cv2.imwrite(str(snapshot_path), np.zeros((8, 8, 3), dtype=np.uint8))
    clip_path.write_bytes(b"test clip")
    events = pd.DataFrame(
        [
            {
                "event_id": "event-1",
                "started_at": "2026-01-01 00:00:00",
                "ended_at": "2026-01-01 00:00:05",
                "peak_score": 0.9,
                "threshold": 0.5,
                "snapshot_path": str(snapshot_path),
                "clip_path": str(clip_path),
            }
        ]
    )
    monkeypatch.setattr("app.alerts.list_recent_events", lambda _path: events)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=10)

    snapshot_button = next(
        button for button in app.button if button.key == "view_snapshot_event-1"
    )
    assert snapshot_button.label == "Snapshot"
    snapshot_button.click().run(timeout=10)
    assert app.session_state["selected_event_media"]["kind"] == "snapshot"
    assert "Selected Alert Snapshot" in [
        item.value for item in app.get("subheader")
    ]
    assert len(app.get("image")) == 1

    clip_button = next(
        button for button in app.button if button.key == "view_clip_event-1"
    )
    assert clip_button.label == "Clip"
    clip_button.click().run(timeout=10)
    assert app.session_state["selected_event_media"]["kind"] == "clip"
    assert "Selected Alert Clip" in [item.value for item in app.get("subheader")]
    assert not app.exception


def test_active_alert_disables_clip_button(tmp_path, monkeypatch):
    snapshot_path = tmp_path / "snapshot.jpg"
    assert cv2.imwrite(str(snapshot_path), np.zeros((8, 8, 3), dtype=np.uint8))
    events = pd.DataFrame(
        [
            {
                "event_id": "event-active",
                "started_at": "2026-01-01 00:00:00",
                "ended_at": None,
                "peak_score": 0.9,
                "threshold": 0.5,
                "snapshot_path": str(snapshot_path),
                "clip_path": None,
            }
        ]
    )
    monkeypatch.setattr("app.alerts.list_recent_events", lambda _path: events)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=10)

    clip_button = next(
        button for button in app.button if button.key == "view_clip_event-active"
    )
    assert clip_button.disabled
    assert not app.exception


def test_clear_alert_table_hides_rows_without_deleting_media(tmp_path, monkeypatch):
    snapshot_path = tmp_path / "snapshot.jpg"
    clip_path = tmp_path / "clip.webm"
    assert cv2.imwrite(str(snapshot_path), np.zeros((8, 8, 3), dtype=np.uint8))
    clip_path.write_bytes(b"event media")
    events = pd.DataFrame(
        [
            {
                "event_id": "event-1",
                "started_at": "2026-01-01 00:00:00",
                "ended_at": "2026-01-01 00:00:05",
                "peak_score": 0.9,
                "threshold": 0.5,
                "snapshot_path": str(snapshot_path),
                "clip_path": str(clip_path),
            }
        ]
    )
    monkeypatch.setattr("app.alerts.list_recent_events", lambda _path: events)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=10)

    clear_button = next(
        button for button in app.button if button.key == "clear_alert_table"
    )
    clear_button.click().run(timeout=10)

    assert app.session_state["hidden_event_ids"] == {"event-1"}
    assert clip_path.is_file()
    assert len(events) == 1
    assert not any(
        button.key in {"view_snapshot_event-1", "view_clip_event-1"}
        for button in app.button
    )
    assert not app.exception
