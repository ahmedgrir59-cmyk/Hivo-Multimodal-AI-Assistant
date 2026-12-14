import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import numpy as np

from multimodal_assistant.gesture_pipeline import (
    CapturedFrame,
    DiagnosticIntentSink,
    FrameReadKind,
    FrameReadResult,
    GestureFramePipeline,
    PipelineStepStatus,
)
from multimodal_assistant.gestures import GestureInterpreter, Landmark
from multimodal_assistant.mediapipe_provider import MediaPipeHandLandmarkerProvider


class FakeLandmarker:
    def __init__(self, results=None):
        self.results = list(results or [])
        self.calls = []
        self.closed = 0

    def detect_for_video(self, image, timestamp_ms):
        self.calls.append((image, timestamp_ms))
        return self.results.pop(0)

    def close(self):
        self.closed += 1


class FakeMediaPipe:
    def __init__(self, landmarker):
        self.landmarker = landmarker
        self.options = []
        self.images = []

        class BaseOptions:
            class Delegate:
                CPU = "cpu"

            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class HandLandmarkerOptions:
            def __init__(inner, **kwargs):
                inner.kwargs = kwargs
                self.options.append(inner)

        class HandLandmarker:
            @staticmethod
            def create_from_options(options):
                return landmarker

        class Image:
            def __init__(inner, *, image_format, data):
                inner.image_format = image_format
                inner.data = data
                self.images.append(inner)

        self.tasks = SimpleNamespace(
            BaseOptions=BaseOptions,
            vision=SimpleNamespace(
                HandLandmarker=HandLandmarker,
                HandLandmarkerOptions=HandLandmarkerOptions,
                RunningMode=SimpleNamespace(VIDEO="video"),
            ),
        )
        self.Image = Image
        self.ImageFormat = SimpleNamespace(SRGB="srgb")


def fake_result(*hands):
    return SimpleNamespace(hand_landmarks=[
        [SimpleNamespace(x=x, y=y, z=0.0) for x, y in points]
        for points in hands
    ])


def points(offset=0.0):
    return [(min(1.0, 0.1 * i + offset), 0.4) for i in range(21)]


class FakeFrameSource:
    def __init__(self, *frames):
        self.frames = list(frames)
        self.closed = 0

    def read(self, timeout_seconds):
        return self.frames.pop(0)

    def close(self):
        self.closed += 1


class MediaPipeProviderTests(unittest.TestCase):
    def setUp(self):
        # Reuse this checked-in test file as a read-only path fixture. The fake
        # runtime never parses the file as a model, and tests need no temp writes.
        self.model_path = os.path.abspath(__file__)

    def make_provider(self, results):
        self.landmarker = FakeLandmarker(results)
        self.mp = FakeMediaPipe(self.landmarker)
        self.provider = MediaPipeHandLandmarkerProvider(
            self.model_path, mediapipe_module=self.mp, numpy_module=np
        )

    def test_lazy_module_import_does_not_import_mediapipe_or_numpy(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.abspath("src")
        code = (
            "import sys; import multimodal_assistant.mediapipe_provider; "
            "assert 'mediapipe' not in sys.modules; "
            "assert 'numpy' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_converts_bgr_to_rgb_configures_cpu_video_two_hands_and_maps_points(self):
        self.make_provider([fake_result(points())])
        frame = np.array([[[11, 22, 33]]], dtype=np.uint8)

        detected = self.provider.detect(frame, 12.0)

        self.assertEqual(self.mp.images[0].image_format, "srgb")
        self.assertEqual(self.mp.images[0].data[0, 0].tolist(), [33, 22, 11])
        options = self.mp.options[0].kwargs
        self.assertEqual(options["running_mode"], "video")
        self.assertEqual(options["num_hands"], 2)
        self.assertEqual(options["base_options"].kwargs["model_asset_path"], self.model_path)
        self.assertEqual(options["base_options"].kwargs["delegate"], "cpu")
        self.assertEqual(self.landmarker.calls[0][1], 12000)
        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0][0], Landmark(0.0, 0.4))
        self.assertEqual(len(detected[0]), 21)
        self.provider.close()
        self.assertEqual(self.landmarker.closed, 1)

    def test_capture_times_are_converted_to_increasing_video_milliseconds(self):
        self.make_provider([fake_result(points()), fake_result(points())])
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        self.provider.detect(frame, 5.0)
        self.provider.detect(frame, 5.04)

        self.assertEqual([call[1] for call in self.landmarker.calls], [5000, 5040])

    def test_nonincreasing_millisecond_timestamp_is_rejected_before_inference(self):
        self.make_provider([fake_result(points())])
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        self.provider.detect(frame, 5.0000)
        with self.assertRaises(ValueError):
            self.provider.detect(frame, 5.00004)
        self.assertEqual(len(self.landmarker.calls), 1)

    def test_pipeline_rejects_second_hand_without_emitting_intents(self):
        self.make_provider([fake_result(points(), points(0.01))])
        source = FakeFrameSource(FrameReadResult(
            FrameReadKind.FRAME, CapturedFrame(5.0, np.zeros((2, 2, 3), dtype=np.uint8))
        ))
        sink = DiagnosticIntentSink()
        pipeline = GestureFramePipeline(
            source_factory=lambda: source,
            landmark_provider_factory=lambda: self.provider,
            interpreter=GestureInterpreter(sink, clock=lambda: 5.0),
            diagnostic_sink=sink,
        )
        pipeline.resume()

        self.assertEqual(pipeline.process_next(), PipelineStepStatus.MULTIPLE_HANDS)
        self.assertEqual(sink.intents, [])
        self.assertTrue(pipeline.close())

    def test_missing_model_is_rejected_before_loading_optional_runtime(self):
        missing_path = os.path.join(
            os.path.dirname(__file__), f"__missing-{uuid4().hex}.task"
        )
        with self.assertRaises(FileNotFoundError):
            MediaPipeHandLandmarkerProvider(
                missing_path,
                mediapipe_module=Mock(), numpy_module=Mock(),
            )


if __name__ == "__main__":
    unittest.main()
