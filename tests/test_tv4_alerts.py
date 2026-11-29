import sqlite3
import time

import av
import cv2
import numpy as np
import pandas as pd

from app.alerts import (
    EventRecorder,
    HysteresisAlert,
    browser_compatible_clip_path,
    list_recent_events,
)


def test_hysteresis_starts_clears_and_reopens_during_cooldown():
    alert = HysteresisAlert(
        threshold=0.6,
        low_margin=0.1,
        trigger_count=3,
        clear_count=3,
        cooldown_seconds=5,
    )

    assert not alert.update(0.7, 0.0)["started"]
    assert not alert.update(0.8, 1.0)["started"]
    started = alert.update(0.65, 2.0)
    assert started["started"]
    assert started["started_at"] == 0.0
    assert alert.active

    assert not alert.update(0.4, 3.0)["cleared"]
    assert not alert.update(0.45, 4.0)["cleared"]
    cleared = alert.update(0.3, 5.0)
    assert cleared["cleared"]
    assert cleared["cooldown_until"] == 10.0
    assert not alert.active

    resumed = alert.update(0.7, 7.0)
    assert resumed["resumed"]
    assert alert.active


def test_hysteresis_at_zero_threshold_can_clear_on_zero_score():
    alert = HysteresisAlert(threshold=0.0, trigger_count=1, clear_count=1)

    assert alert.update(0.2, 0.0)["started"]
    assert alert.update(0.0, 1.0)["cleared"]


def test_hysteresis_threshold_change_updates_clear_level_and_resets_counts():
    alert = HysteresisAlert(
        threshold=0.5,
        low_margin=0.15,
        trigger_count=2,
        clear_count=2,
    )
    assert not alert.update(0.6, 0.0)["started"]

    alert.set_threshold(0.7)

    assert alert.threshold == 0.7
    assert abs(alert.low_threshold - 0.55) < 1e-12
    assert not alert.update(0.6, 1.0)["started"]
    assert not alert.update(0.7, 2.0)["started"]
    started = alert.update(0.75, 3.0)
    assert started["started"]
    assert started["started_at"] == 2.0


def test_event_recorder_applies_threshold_without_stopping_worker(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    recorder = EventRecorder(
        output_dir=tmp_path / "events",
        db_path=tmp_path / "events.db",
        threshold=0.5,
    )
    try:
        recorder.set_threshold(0.73)
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline and recorder.alert.threshold != 0.73:
            time.sleep(0.01)

        assert recorder.alert.threshold == 0.73
        assert abs(recorder.alert.low_threshold - 0.63) < 1e-12
        assert recorder._thread.is_alive()
        assert recorder.get_error() is None
    finally:
        assert recorder.close(timeout=5)


def test_legacy_mp4_clip_gets_a_browser_compatible_copy(tmp_path):
    clip_path = tmp_path / "legacy.mp4"
    writer = cv2.VideoWriter(
        str(clip_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (32, 32),
    )
    assert writer.isOpened()
    for index in range(3):
        writer.write(np.full((32, 32, 3), index * 40, dtype=np.uint8))
    writer.release()

    playback_path = browser_compatible_clip_path(clip_path)

    assert playback_path.suffix == ".webm"
    assert playback_path.is_file()
    assert clip_path.is_file()
    capture = cv2.VideoCapture(str(playback_path))
    try:
        assert capture.isOpened()
        assert capture.read()[0]
    finally:
        capture.release()


def test_event_recorder_saves_snapshot_clip_and_sqlite_event(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    recorder = EventRecorder(
        output_dir=tmp_path / "events",
        db_path=tmp_path / "events.db",
        fps=10,
        threshold=0.5,
        pre_seconds=0.3,
        buffer_seconds=1.0,
        cooldown_seconds=0.1,
        trigger_count=2,
        clear_count=2,
        max_width=64,
    )
    try:
        for index in range(11):
            recorder.add_frame(
                np.full((32, 32, 3), index * 10, dtype=np.uint8),
                index / 10,
            )
        recorder.add_score({"score": 0.7, "timestamp_seconds": 0.4})
        recorder.add_score({"score": 0.8, "timestamp_seconds": 0.5})
        deadline = time.monotonic() + 3
        active_event = None
        while time.monotonic() < deadline:
            with sqlite3.connect(tmp_path / "events.db") as connection:
                active_event = connection.execute(
                    "SELECT ended_at, clip_path FROM events"
                ).fetchone()
            if active_event is not None:
                break
            time.sleep(0.01)
        assert active_event == (None, None)

        recorder.add_score({"score": 0.2, "timestamp_seconds": 0.6})
        recorder.add_score({"score": 0.1, "timestamp_seconds": 0.7})
        assert recorder.close(timeout=5)
    finally:
        if recorder._thread.is_alive():
            recorder.close(timeout=5)

    events = list_recent_events(tmp_path / "events.db")
    assert len(events) == 1
    assert events.iloc[0]["peak_score"] == 0.8
    assert (tmp_path / "events" / f"{events.iloc[0]['event_id']}.jpg").is_file()
    clip_path = tmp_path / "events" / f"{events.iloc[0]['event_id']}.webm"
    assert clip_path.is_file()
    capture = __import__("cv2").VideoCapture(str(clip_path))
    try:
        assert capture.isOpened()
        assert capture.read()[0]
    finally:
        capture.release()

    with sqlite3.connect(tmp_path / "events.db") as connection:
        count = connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    assert count == 1


def test_event_clip_uses_table_boundaries_and_peak_raw_score_snapshot(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    recorder = EventRecorder(
        output_dir=tmp_path / "events",
        db_path=tmp_path / "events.db",
        fps=10,
        threshold=0.5,
        pre_seconds=0,
        buffer_seconds=1.5,
        cooldown_seconds=0.2,
        trigger_count=1,
        clear_count=1,
        max_width=64,
    )
    try:
        for index in (0, 1, 2, 4, 8, 10, 11, 13):
            recorder.add_frame(
                np.full((32, 32, 3), index * 10, dtype=np.uint8),
                index / 10,
                index,
            )
        recorder.add_score(
            {
                "score": 0.9,
                "timestamp_seconds": 0.4,
                "inference_timestamp_seconds": 0.8,
                "frame_index": 4,
                "raw_score": 0.7,
            }
        )
        recorder.add_score(
            {
                "score": 0.1,
                "timestamp_seconds": 1.0,
                "inference_timestamp_seconds": 1.0,
                "frame_index": 10,
                "raw_score": 0.95,
            }
        )
        recorder.finish_input(1.3)

        deadline = time.monotonic() + 3
        event = None
        while time.monotonic() < deadline:
            events = list_recent_events(tmp_path / "events.db")
            if not events.empty and not pd.isna(events.iloc[0]["ended_at"]):
                event = events.iloc[0]
                break
            time.sleep(0.01)
        assert event is not None
        assert event["started_at"] == 0.4
        assert event["ended_at"] == 1.2
        snapshot = cv2.imread(str(event["snapshot_path"]))
        assert snapshot is not None
        assert abs(float(snapshot.mean()) - 100) < 5

        container = av.open(str(event["clip_path"]))
        try:
            frames = list(container.decode(video=0))
            duration_seconds = container.duration / 1_000_000
        finally:
            container.close()
        assert [round(float(frame.time), 2) for frame in frames] == [
            0.0,
            0.4,
            0.6,
            0.7,
        ]
        assert abs(duration_seconds - 0.8) < 0.05
    finally:
        assert recorder.close(timeout=5)


def test_uploaded_clip_is_cut_from_original_video_timestamps(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    source_path = tmp_path / "source.avi"
    source_writer = cv2.VideoWriter(
        str(source_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (32, 32),
    )
    assert source_writer.isOpened()
    for index in range(12):
        source_writer.write(np.full((32, 32, 3), index * 10, dtype=np.uint8))
    source_writer.release()

    recorder = EventRecorder(
        output_dir=tmp_path / "events",
        db_path=tmp_path / "events.db",
        fps=10,
        threshold=0.5,
        pre_seconds=0,
        buffer_seconds=1.0,
        cooldown_seconds=0.2,
        trigger_count=1,
        clear_count=1,
        max_width=64,
        source_path=source_path,
    )
    try:
        for index in range(12):
            recorder.add_frame(
                np.full((32, 32, 3), index * 10, dtype=np.uint8),
                index / 10,
                index,
            )
        recorder.add_score(
            {
                "score": 0.9,
                "raw_score": 0.9,
                "timestamp_seconds": 0.4,
                "frame_index": 4,
            }
        )
        recorder.add_score(
            {
                "score": 0.1,
                "raw_score": 0.1,
                "timestamp_seconds": 0.6,
                "frame_index": 6,
            }
        )
        recorder.finish_input(0.9)
        assert recorder.close(timeout=5)
    finally:
        if recorder._thread.is_alive():
            recorder.close(timeout=5)

    event = list_recent_events(tmp_path / "events.db").iloc[0]
    assert event["started_at"] == 0.4
    assert event["ended_at"] == 0.8
    capture = cv2.VideoCapture(str(event["clip_path"]))
    try:
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    assert len(frames) == 5
    assert abs(float(frames[0].mean()) - 40) < 8
    assert abs(float(frames[-1].mean()) - 80) < 8


def test_live_event_finalizes_after_cooldown_without_stop(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    recorder = EventRecorder(
        output_dir=tmp_path / "events",
        db_path=tmp_path / "events.db",
        fps=10,
        threshold=0.5,
        pre_seconds=0.1,
        buffer_seconds=0.5,
        cooldown_seconds=0.1,
        trigger_count=1,
        clear_count=1,
        max_width=64,
        realtime_cooldown=True,
    )
    try:
        for index in range(3):
            recorder.add_frame(
                np.full((32, 32, 3), index * 20, dtype=np.uint8),
                index / 10,
            )
        recorder.add_score({"score": 0.9, "timestamp_seconds": 0.2})
        recorder.add_score({"score": 0.1, "timestamp_seconds": 0.3})

        deadline = time.monotonic() + 3
        events = list_recent_events(tmp_path / "events.db")
        while time.monotonic() < deadline:
            events = list_recent_events(tmp_path / "events.db")
            if not events.empty and not pd.isna(events.iloc[0]["ended_at"]):
                break
            time.sleep(0.01)

        assert not events.empty
        assert not pd.isna(events.iloc[0]["ended_at"])
        assert recorder._thread.is_alive()
        assert not recorder.is_active()
    finally:
        assert recorder.close(timeout=5)
