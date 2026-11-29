import queue
import threading
import time
from fractions import Fraction

import numpy as np

from app.live_video import LiveVideoProcessor


class FakeVideoSource:
    fps = 25.0
    error = None

    def __init__(self):
        self.frames = queue.Queue()

    def is_ended(self):
        return False

    def add_frame(self, frame, frame_index, timestamp):
        self.frames.put((frame, frame_index, timestamp))

    def read_with_metadata(self, timeout=0):
        try:
            frame, frame_index, timestamp = self.frames.get(timeout=timeout)
        except queue.Empty:
            return False, None, None, None
        return True, frame, frame_index, timestamp


class BlockingInference:
    frame_step = 1

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.processed = []
        self.processed_latest = threading.Event()

    def process_frame(self, _frame, frame_index, _timestamp):
        if frame_index == 0:
            self.started.set()
            self.release.wait()
        self.processed.append(frame_index)
        if frame_index == 2:
            self.processed_latest.set()
        return None


def test_source_frames_are_recorded_without_preview_callbacks():
    class FrameCollector:
        def __init__(self):
            self.indices = []

        def add_frame(self, _frame, _timestamp, frame_index):
            self.indices.append(frame_index)

    class NoScoreInference:
        frame_step = 1

        def process_frame(self, _frame, _frame_index, _timestamp):
            return None

    source = FakeVideoSource()
    alerts = FrameCollector()
    processor = LiveVideoProcessor(source, NoScoreInference(), alerts=alerts)
    try:
        for index in range(3):
            source.add_frame(
                np.full((2, 2, 3), index, dtype=np.uint8),
                index,
                index / 25,
            )

        deadline = time.monotonic() + 1
        while time.monotonic() < deadline and len(alerts.indices) < 3:
            time.sleep(0.01)

        assert alerts.indices == [0, 1, 2]
        preview = processor.next_frame(0, Fraction(1, 90000))
        np.testing.assert_array_equal(
            preview.to_ndarray(format="bgr24"),
            np.full((2, 2, 3), 2, dtype=np.uint8),
        )
    finally:
        processor.stop()


def test_slow_inference_does_not_block_preview_and_stale_work_is_dropped():
    source = FakeVideoSource()
    inference = BlockingInference()
    processor = LiveVideoProcessor(source, inference)
    time_base = Fraction(1, 90000)
    frame_results = []

    try:
        source.add_frame(np.zeros((2, 2, 3), dtype=np.uint8), 0, 0.0)
        callback = threading.Thread(
            target=lambda: frame_results.append(processor.next_frame(0, time_base))
        )
        callback.start()

        assert inference.started.wait(timeout=1)
        callback.join(timeout=1)
        assert not callback.is_alive()
        np.testing.assert_array_equal(
            frame_results[0].to_ndarray(format="bgr24"),
            np.zeros((2, 2, 3), dtype=np.uint8),
        )

        source.add_frame(np.ones((2, 2, 3), dtype=np.uint8), 1, 0.04)
        source.add_frame(np.full((2, 2, 3), 2, dtype=np.uint8), 2, 0.08)
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline and not source.frames.empty():
            time.sleep(0.01)

        inference.release.set()
        assert inference.processed_latest.wait(timeout=1)
        assert inference.processed == [0, 2]
    finally:
        inference.release.set()
        processor.stop()
