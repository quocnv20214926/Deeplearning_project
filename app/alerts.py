"""[Owner: TV4] Threshold + hysteresis (>= N consecutive snippets) -> events; save snapshot + short clip,
log to SQLite (results/events.db); optionally send Telegram (token in .env)."""

import math
import os
import sqlite3
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd


def threshold_alerts(scores, threshold):
    """Return score rows at or above a probability threshold."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if "score" not in scores.columns:
        raise ValueError("scores must contain a 'score' column")
    return scores.loc[scores["score"] >= threshold].copy()


class _TimestampedWebMWriter:
    def __init__(self, path, fps, frame, start_timestamp):
        self.container = av.open(str(path), mode="w", format="webm")
        self.stream = self.container.add_stream(
            "libvpx", rate=Fraction(fps).limit_denominator()
        )
        self.stream.width = frame.shape[1]
        self.stream.height = frame.shape[0]
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1000)
        self.stream.codec_context.time_base = Fraction(1, 1000)
        self.start_timestamp = float(start_timestamp)
        self.pending_frame = None
        self.pending_pts = None
        self.closed = False

    def _encode(self, frame):
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def write(self, frame, timestamp):
        pts = max(0, round((float(timestamp) - self.start_timestamp) * 1000))
        if self.pending_pts is not None and pts <= self.pending_pts:
            return

        encoded_frame = av.VideoFrame.from_ndarray(frame, format="bgr24").reformat(
            format=self.stream.pix_fmt
        )
        encoded_frame.pts = pts
        encoded_frame.time_base = Fraction(1, 1000)
        if self.pending_frame is not None:
            self.pending_frame.duration = max(1, pts - self.pending_pts)
            self._encode(self.pending_frame)
        self.pending_frame = encoded_frame
        self.pending_pts = pts

    def close(self, end_timestamp):
        if self.pending_frame is None:
            self.container.close()
            self.closed = True
            return
        end_pts = max(
            self.pending_pts + 1,
            round((float(end_timestamp) - self.start_timestamp) * 1000),
        )
        self.pending_frame.duration = end_pts - self.pending_pts
        self._encode(self.pending_frame)
        self.pending_frame = None
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        self.closed = True

    def abort(self):
        if not self.closed:
            self.container.close()
            self.closed = True


class HysteresisAlert:
    """Trigger after consecutive high scores and clear after low scores."""

    def __init__(
        self,
        threshold,
        low_margin=0.1,
        trigger_count=3,
        clear_count=3,
        cooldown_seconds=5.0,
    ):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if not 0 <= low_margin <= 1:
            raise ValueError("low_margin must be between 0 and 1")
        if trigger_count < 1 or clear_count < 1:
            raise ValueError("trigger_count and clear_count must be positive")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds cannot be negative")

        self.threshold = float(threshold)
        self.low_margin = float(low_margin)
        self.low_threshold = max(0.0, self.threshold - self.low_margin)
        self.trigger_count = int(trigger_count)
        self.clear_count = int(clear_count)
        self.cooldown_seconds = float(cooldown_seconds)
        self.active = False
        self.cooldown_until = None
        self._high_count = 0
        self._low_count = 0
        self._first_high_timestamp = None

    def set_threshold(self, threshold):
        threshold = float(threshold)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = threshold
        self.low_threshold = max(0.0, threshold - self.low_margin)
        self._high_count = 0
        self._low_count = 0
        self._first_high_timestamp = None

    def update(self, score, timestamp):
        score = float(score)
        timestamp = float(timestamp)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("score must be between 0 and 1")
        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")

        transition = {"started": False, "resumed": False, "cleared": False}
        if self.cooldown_until is not None:
            if timestamp >= self.cooldown_until:
                self.cooldown_until = None
            elif score >= self.threshold:
                self.active = True
                self.cooldown_until = None
                self._low_count = 0
                transition["resumed"] = True
                return transition

        if not self.active:
            if score >= self.threshold:
                if self._high_count == 0:
                    self._first_high_timestamp = timestamp
                self._high_count += 1
                if self._high_count >= self.trigger_count:
                    self.active = True
                    self._low_count = 0
                    transition["started"] = True
                    transition["started_at"] = self._first_high_timestamp
                    self._high_count = 0
                    self._first_high_timestamp = None
            else:
                self._high_count = 0
                self._first_high_timestamp = None
            return transition

        if score < self.low_threshold or (
            self.low_threshold == 0.0 and score == 0.0
        ):
            self._low_count += 1
            if self._low_count >= self.clear_count:
                self.active = False
                self.cooldown_until = timestamp + self.cooldown_seconds
                self._low_count = 0
                transition["cleared"] = True
                transition["cooldown_until"] = self.cooldown_until
        else:
            self._low_count = 0
        return transition


class EventRecorder:
    """Buffer source frames and save event media/logs away from the video callback."""

    def __init__(
        self,
        output_dir="results/events",
        db_path="results/events.db",
        fps=30.0,
        threshold=0.5,
        pre_seconds=0.0,
        buffer_seconds=None,
        cooldown_seconds=5.0,
        low_margin=0.1,
        trigger_count=3,
        clear_count=3,
        max_width=640,
        max_queued_frames=90,
        telegram_token=None,
        telegram_chat_id=None,
        realtime_cooldown=False,
        source_path=None,
    ):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a positive finite number")
        if pre_seconds < 0:
            raise ValueError("pre_seconds cannot be negative")
        if buffer_seconds is not None and buffer_seconds < pre_seconds:
            raise ValueError("buffer_seconds must be at least pre_seconds")
        if max_queued_frames < 1 or max_width < 1:
            raise ValueError("max_queued_frames and max_width must be positive")

        self.output_dir = Path(output_dir)
        self.db_path = Path(db_path)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.source_fps = float(fps)
        self.fps = min(self.source_fps, 30.0)
        self.pre_seconds = float(pre_seconds)
        self.buffer_seconds = float(
            buffer_seconds
            if buffer_seconds is not None
            else max(5.0, self.pre_seconds)
        )
        self.max_width = int(max_width)
        self.source_path = Path(source_path) if source_path is not None else None
        self.realtime_cooldown = bool(realtime_cooldown)
        self.cooldown_seconds = float(cooldown_seconds)
        self.alert = HysteresisAlert(
            threshold,
            low_margin=low_margin,
            trigger_count=trigger_count,
            clear_count=clear_count,
            cooldown_seconds=cooldown_seconds,
        )
        self.telegram_token = telegram_token or os.getenv("TELEGRAM_BOT_TOKEN")
        self.telegram_chat_id = telegram_chat_id or os.getenv("TELEGRAM_CHAT_ID")

        self._condition = threading.Condition()
        self._events = deque()
        self._max_queued_frames = max_queued_frames
        self._queued_frames = 0
        self._stopping = False
        self._input_finished = False
        self._error_lock = threading.Lock()
        self._error = None
        self._status_lock = threading.Lock()
        self._event_active = False
        self._ring = deque()
        self._ring_bytes = 0
        self._active_event = None
        self._event_frame_file = None
        self._event_frame_index = []
        self._last_spooled_timestamp = None
        self._score_history = deque(maxlen=self.alert.trigger_count)
        self._cooldown_deadline_monotonic = None
        self._thread = threading.Thread(
            target=self._run, name="event-recorder", daemon=True
        )
        self._initialize_database()
        self._thread.start()

    def _initialize_database(self):
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    peak_score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    snapshot_path TEXT,
                    clip_path TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    telegram_error TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS events_started_at_idx ON events(started_at)"
            )

    def add_frame(self, frame, timestamp, frame_index=None):
        """Queue a frame without blocking the source/video thread."""
        with self._condition:
            if self._stopping or self._input_finished:
                return
            if self._queued_frames >= self._max_queued_frames:
                with self._status_lock:
                    drop_stale_frame = not self._event_active
                if drop_stale_frame:
                    for index, event in enumerate(self._events):
                        if event[0] == "frame":
                            del self._events[index]
                            self._queued_frames -= 1
                            break
            self._events.append(
                ("frame", frame.copy(), float(timestamp), frame_index)
            )
            self._queued_frames += 1
            self._condition.notify()

    def add_score(self, score_row):
        """Queue a smoothed inference score for hysteresis evaluation."""
        with self._condition:
            if self._stopping or self._input_finished:
                return
            self._events.append(("score", dict(score_row)))
            self._condition.notify()

    def finish_input(self, timestamp):
        """Finalize an event when a finite video source reaches EOF."""
        with self._condition:
            if self._stopping or self._input_finished:
                return
            self._input_finished = True
            self._events.append(("finish", float(timestamp)))
            self._condition.notify()

    def set_threshold(self, threshold):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        with self._condition:
            if self._stopping:
                return
            self._events.append(("threshold", float(threshold)))
            self._condition.notify()

    def _run(self):
        while True:
            finish_cooldown = False
            with self._condition:
                while not self._events and not self._stopping:
                    timeout = 0.25
                    if self._cooldown_deadline_monotonic is not None:
                        timeout = min(
                            timeout,
                            max(
                                0.0,
                                self._cooldown_deadline_monotonic - time.monotonic(),
                            ),
                        )
                    self._condition.wait(timeout=timeout)
                    if (
                        not self._events
                        and self._cooldown_deadline_monotonic is not None
                        and time.monotonic() >= self._cooldown_deadline_monotonic
                    ):
                        finish_cooldown = True
                        break
                if finish_cooldown and self._events:
                    finish_cooldown = False
                if not self._events and self._stopping:
                    break
                event = None if finish_cooldown else self._events.popleft()
                if event is not None and event[0] == "frame":
                    self._queued_frames -= 1
            try:
                if finish_cooldown:
                    self._finish_cooldown()
                elif event[0] == "frame":
                    self._handle_frame(event[1], event[2], event[3])
                elif event[0] == "score":
                    self._handle_score(event[1])
                elif event[0] == "threshold":
                    self.alert.set_threshold(event[1])
                else:
                    self._finish_input(event[1])
            except (
                OSError,
                sqlite3.Error,
                av.error.FFmpegError,
                cv2.error,
                urllib.error.URLError,
                ValueError,
            ) as exc:
                with self._error_lock:
                    self._error = str(exc)
        self._finalize_event()

    def _finish_cooldown(self):
        if self._active_event is None or self.alert.cooldown_until is None:
            self._cooldown_deadline_monotonic = None
            return
        self._active_event["ended_at"] = self.alert.cooldown_until
        self._finalize_event()

    def _finish_input(self, timestamp):
        if self._active_event is None:
            return
        deadline = self.alert.cooldown_until
        ended_at = min(timestamp, deadline) if deadline is not None else timestamp
        self._active_event["ended_at"] = max(
            self._active_event["started_at"], ended_at
        )
        self._finalize_event()

    def _prepare_frame(self, frame):
        height, width = frame.shape[:2]
        target_width = min(width, self.max_width)
        if target_width % 2:
            target_width -= 1
        target_width = max(2, target_width)
        target_height = max(2, round(height * target_width / width))
        if target_height % 2:
            target_height -= 1
        target_height = max(2, target_height)
        if (target_width, target_height) != (width, height):
            frame = cv2.resize(
                frame,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
        return frame

    def _encode_frame(self, frame):
        frame = self._prepare_frame(frame)
        ok, encoded = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        if not ok:
            raise OSError("Could not encode an event frame")
        return encoded.tobytes()

    def _handle_frame(self, frame, timestamp, frame_index=None):
        if self._ring and timestamp < self._ring[-1][0]:
            return
        encoded = self._encode_frame(frame)
        self._ring.append((timestamp, frame_index, encoded))
        self._ring_bytes += len(encoded)
        while self._ring and timestamp - self._ring[0][0] > self.buffer_seconds:
            _, _, expired = self._ring.popleft()
            self._ring_bytes -= len(expired)

        if self._active_event is not None:
            deadline = self.alert.cooldown_until
            if deadline is not None and timestamp > deadline:
                self._active_event["ended_at"] = deadline
                self._finalize_event()
                return
            self._append_event_frame(timestamp, encoded)
            self._write_snapshot_candidate()
            if deadline is not None and timestamp >= deadline:
                self._active_event["ended_at"] = deadline
                self._finalize_event()

    def _handle_score(self, row):
        score = float(row["score"])
        timestamp = float(row["timestamp_seconds"])
        self._score_history.append(dict(row))
        deadline = self.alert.cooldown_until
        if (
            self._active_event is not None
            and deadline is not None
            and timestamp >= deadline
        ):
            self._active_event["ended_at"] = deadline
            self._finalize_event()
        transition = self.alert.update(score, timestamp)
        if transition["cleared"] and self.realtime_cooldown:
            self._cooldown_deadline_monotonic = (
                time.monotonic() + self.cooldown_seconds
            )
            with self._condition:
                self._condition.notify()
        elif transition["resumed"]:
            self._cooldown_deadline_monotonic = None
        with self._status_lock:
            self._event_active = self.alert.active or self.alert.cooldown_until is not None

        if transition["started"]:
            candidates = [
                candidate
                for candidate in self._score_history
                if float(candidate["timestamp_seconds"])
                >= float(transition["started_at"])
                and float(candidate["score"]) >= self.alert.threshold
            ]
            snapshot_row = max(
                candidates or [row],
                key=lambda candidate: float(
                    candidate.get("raw_score", candidate["score"])
                ),
            )
            self._start_event(
                float(transition["started_at"]),
                score,
                str(row.get("predicted_class", "")),
                snapshot_row,
            )
        elif transition["resumed"] and self._active_event is not None:
            self._active_event["peak_score"] = max(
                self._active_event["peak_score"], score
            )

        if self._active_event is not None:
            if score > self._active_event["peak_score"]:
                self._active_event["peak_score"] = score
                self._active_event["predicted_class"] = str(
                    row.get("predicted_class", "")
                )
            self._consider_snapshot(row)
            self._active_event["last_score_timestamp"] = timestamp
            self._persist_event(self._active_event)

    def _start_event(self, started_at, score, predicted_class, snapshot_row):
        event_id = uuid.uuid4().hex
        clip_path = self.output_dir / f"{event_id}.webm"
        snapshot_path = self.output_dir / f"{event_id}.jpg"
        clip_start = max(0.0, started_at - self.pre_seconds)
        event = {
            "event_id": event_id,
            "started_at": started_at,
            "clip_start": clip_start,
            "peak_score": score,
            "peak_raw_score": float(
                snapshot_row.get("raw_score", snapshot_row["score"])
            ),
            "threshold": self.alert.threshold,
            "predicted_class": predicted_class,
            "clip_path": str(clip_path),
            "snapshot_path": str(snapshot_path),
            "last_score_timestamp": started_at,
            "snapshot_timestamp": float(snapshot_row["timestamp_seconds"]),
            "snapshot_frame_index": snapshot_row.get("frame_index"),
            "snapshot_saved_frame_index": None,
            "snapshot_saved_timestamp": None,
            "snapshot_fallback_saved": False,
        }

        buffered = [
            (ts, index, data)
            for ts, index, data in self._ring
            if ts >= clip_start - 1e-9
        ]
        self._active_event = event
        with self._status_lock:
            self._event_active = True
        self._event_frame_file = (
            None
            if self.source_path is not None
            else tempfile.TemporaryFile(mode="w+b", dir=self.output_dir)
        )
        self._event_frame_index = []
        self._last_spooled_timestamp = None
        for timestamp, _, encoded in buffered:
            self._append_event_frame(timestamp, encoded)
        self._write_snapshot_candidate()

    def _append_event_frame(self, timestamp, encoded):
        if (
            self.source_path is not None
            or self._event_frame_file is None
            or timestamp < self._active_event["clip_start"] - 1e-9
            or (
                self._last_spooled_timestamp is not None
                and timestamp <= self._last_spooled_timestamp
            )
        ):
            return
        offset = self._event_frame_file.tell()
        self._event_frame_file.write(encoded)
        self._event_frame_index.append((timestamp, offset, len(encoded)))
        self._last_spooled_timestamp = timestamp

    def _consider_snapshot(self, row):
        if self._active_event is None:
            return
        raw_score = float(row.get("raw_score", row["score"]))
        if raw_score <= self._active_event["peak_raw_score"]:
            return
        self._active_event["peak_raw_score"] = raw_score
        self._active_event["snapshot_timestamp"] = float(row["timestamp_seconds"])
        self._active_event["snapshot_frame_index"] = row.get("frame_index")
        self._active_event["snapshot_saved_frame_index"] = None
        self._active_event["snapshot_saved_timestamp"] = None
        self._active_event["snapshot_fallback_saved"] = False
        self._write_snapshot_candidate()

    def _write_snapshot_candidate(self):
        event = self._active_event
        if event is None:
            return
        target_index = event["snapshot_frame_index"]
        if target_index is None:
            if event["snapshot_saved_timestamp"] == event["snapshot_timestamp"]:
                return
            selected = min(
                self._ring,
                key=lambda item: abs(item[0] - event["snapshot_timestamp"]),
                default=None,
            )
        else:
            selected = next(
                (item for item in self._ring if item[1] == target_index),
                None,
            )
            if selected is not None:
                if event["snapshot_saved_frame_index"] == target_index:
                    return
            elif event["snapshot_fallback_saved"]:
                return
        if selected is None:
            return
        if target_index is not None and selected[1] != target_index:
            selected = min(
                self._ring,
                key=lambda item: abs(item[0] - event["snapshot_timestamp"]),
                default=None,
            )
            if selected is None:
                return

        image = cv2.imdecode(np.frombuffer(selected[2], dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or not cv2.imwrite(event["snapshot_path"], image):
            raise OSError(f"Could not save event snapshot: {event['snapshot_path']}")
        event["snapshot_saved_frame_index"] = selected[1]
        event["snapshot_saved_timestamp"] = event["snapshot_timestamp"]
        event["snapshot_fallback_saved"] = (
            target_index is not None and selected[1] != target_index
        )

    def _decode_spooled_frame(self, offset, size):
        self._event_frame_file.seek(offset)
        encoded = self._event_frame_file.read(size)
        frame = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError("Could not decode buffered event frame")
        return frame

    def _write_spooled_clip(self, event, ended_at):
        if self.source_path is not None:
            self._write_source_clip(event, ended_at)
            return
        if self._event_frame_file is None:
            return
        selected = [
            item
            for item in self._event_frame_index
            if event["clip_start"] - 1e-9 <= item[0] <= ended_at + 1e-9
        ]
        if not selected:
            return

        first_frame = self._decode_spooled_frame(selected[0][1], selected[0][2])
        writer = _TimestampedWebMWriter(
            event["clip_path"], self.fps, first_frame, selected[0][0]
        )
        completed = False
        try:
            writer.write(first_frame, selected[0][0])
            for timestamp, offset, size in selected[1:]:
                writer.write(self._decode_spooled_frame(offset, size), timestamp)
            writer.close(ended_at)
            completed = True
        finally:
            if not completed:
                writer.abort()
                Path(event["clip_path"]).unlink(missing_ok=True)

    def _write_source_clip(self, event, ended_at):
        if not self.source_path.is_file():
            raise FileNotFoundError(f"Original video is unavailable: {self.source_path}")
        capture = cv2.VideoCapture(str(self.source_path))
        if not capture.isOpened():
            capture.release()
            raise OSError(f"Could not open original video: {self.source_path}")

        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(source_fps) or source_fps <= 0:
            source_fps = self.source_fps
        start_frame = max(
            0, math.ceil(event["clip_start"] * source_fps - 1e-9)
        )
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        current_frame = round(capture.get(cv2.CAP_PROP_POS_FRAMES))
        if current_frame > start_frame:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            current_frame = 0

        writer = None
        completed = False
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                timestamp = current_frame / source_fps
                if timestamp > ended_at + 1e-9:
                    break
                if timestamp >= event["clip_start"] - 1e-9:
                    frame = self._prepare_frame(frame)
                    if writer is None:
                        writer = _TimestampedWebMWriter(
                            event["clip_path"], self.fps, frame, timestamp
                        )
                    writer.write(frame, timestamp)
                current_frame += 1
            if writer is not None:
                writer.close(ended_at)
            completed = True
        finally:
            if writer is not None and not completed:
                writer.abort()
                Path(event["clip_path"]).unlink(missing_ok=True)
            capture.release()

    def _close_event_frame_file(self):
        if self._event_frame_file is not None:
            self._event_frame_file.close()
            self._event_frame_file = None
        self._event_frame_index = []
        self._last_spooled_timestamp = None

    def _finalize_event(self):
        event = self._active_event
        if event is None:
            return
        ended_at = event.get(
            "ended_at", event.get("last_score_timestamp", event["started_at"])
        )
        try:
            self._write_spooled_clip(event, ended_at)
        finally:
            self._close_event_frame_file()

        self._persist_event(event, ended_at=ended_at)
        self._send_telegram(event)
        self._active_event = None
        self._score_history.clear()
        self._cooldown_deadline_monotonic = None
        with self._status_lock:
            self._event_active = False

    def _persist_event(self, event, ended_at=None):
        snapshot_exists = Path(event["snapshot_path"]).is_file()
        clip_exists = ended_at is not None and Path(event["clip_path"]).is_file()
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO events (
                    event_id, started_at, ended_at, peak_score, threshold,
                    snapshot_path, clip_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    ended_at = excluded.ended_at,
                    peak_score = excluded.peak_score,
                    threshold = excluded.threshold,
                    snapshot_path = COALESCE(excluded.snapshot_path, events.snapshot_path),
                    clip_path = COALESCE(excluded.clip_path, events.clip_path)
                """,
                (
                    event["event_id"],
                    event["started_at"],
                    ended_at,
                    event["peak_score"],
                    event["threshold"],
                    event["snapshot_path"] if snapshot_exists else None,
                    event["clip_path"] if clip_exists else None,
                ),
            )

    def _send_telegram(self, event):
        if not self.telegram_token or not self.telegram_chat_id:
            return
        text = (
            f"Anomaly alert: score {event['peak_score']:.3f}; "
            f"event {event['event_id']}"
        )
        request = urllib.request.Request(
            f"https://api.telegram.org/bot{self.telegram_token}/sendMessage",
            data=urllib.parse.urlencode(
                {"chat_id": self.telegram_chat_id, "text": text}
            ).encode("utf-8"),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                response.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            with sqlite3.connect(self.db_path) as connection:
                connection.execute(
                    "UPDATE events SET telegram_error = ? WHERE event_id = ?",
                    (str(exc), event["event_id"]),
                )

    def get_error(self):
        with self._error_lock:
            return self._error

    def is_active(self):
        with self._status_lock:
            return self._event_active

    def close(self, timeout=5.0):
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()


def list_recent_events(db_path="results/events.db", limit=50):
    if limit < 1:
        raise ValueError("limit must be positive")
    path = Path(db_path)
    if not path.is_file():
        return pd.DataFrame()
    with sqlite3.connect(path) as connection:
        return pd.read_sql_query(
            """
            SELECT event_id, started_at, ended_at, peak_score, threshold,
                   snapshot_path, clip_path, created_at, telegram_error
            FROM events
            ORDER BY started_at DESC
            LIMIT ?
            """,
            connection,
            params=(int(limit),),
        )


def browser_compatible_clip_path(clip_path):
    """Return a VP8/WebM copy for legacy MP4 clips when browser playback needs it."""
    clip_path = Path(clip_path)
    if clip_path.suffix.lower() != ".mp4":
        return clip_path
    if not clip_path.is_file():
        raise FileNotFoundError(f"Event clip does not exist: {clip_path}")

    webm_path = clip_path.with_name(f"{clip_path.stem}.browser.webm")
    if webm_path.is_file():
        return webm_path

    capture = cv2.VideoCapture(str(clip_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open event clip: {clip_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    success, frame = capture.read()
    if not success:
        capture.release()
        raise OSError(f"Event clip contains no readable frames: {clip_path}")

    with tempfile.NamedTemporaryFile(
        dir=clip_path.parent, suffix=".webm", delete=False
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
    temporary_path.unlink()

    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(
        str(temporary_path),
        cv2.VideoWriter_fourcc(*"VP80"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        capture.release()
        temporary_path.unlink(missing_ok=True)
        raise OSError(f"Could not open browser-compatible clip writer: {webm_path}")

    try:
        while success:
            writer.write(frame)
            success, frame = capture.read()
    finally:
        writer.release()
        capture.release()

    verification = cv2.VideoCapture(str(temporary_path))
    readable = verification.isOpened() and verification.read()[0]
    verification.release()
    if not readable:
        temporary_path.unlink(missing_ok=True)
        raise OSError(f"Could not encode browser-compatible event clip: {webm_path}")

    temporary_path.replace(webm_path)
    return webm_path
