import unittest
from unittest.mock import patch

from multimodal_assistant.camera_source import OpenCVCameraFrameSource
from multimodal_assistant.gesture_pipeline import FrameReadKind


class FakeCapture:
    def __init__(self, index, backend=None, opened=True, reads=None):
        self.index = index
        self.backend = backend
        self.opened = opened
        self.reads = list(reads or [])
        self.settings = []
        self.release_count = 0

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.settings.append((prop, value))
        return True

    def read(self):
        item = self.reads.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def release(self):
        self.release_count += 1


class FakeCV2:
    CAP_ANY = 0
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4
    CAP_PROP_FPS = 5

    def __init__(self, capture):
        self.capture = capture
        self.open_calls = []

    def VideoCapture(self, index, backend):
        self.open_calls.append((index, backend))
        return self.capture


class CameraSourceTests(unittest.TestCase):
    def test_explicit_constructor_opens_only_requested_index_and_emits_monotonic_frame(self):
        image = object()
        capture = FakeCapture(2, reads=[(True, image)])
        cv2 = FakeCV2(capture)
        with patch("multimodal_assistant.camera_source.import_module", return_value=cv2):
            source = OpenCVCameraFrameSource(2, clock=lambda: 123.25)

        self.assertEqual(cv2.open_calls, [(2, cv2.CAP_ANY)])
        result = source.read(0.1)
        self.assertEqual(result.kind, FrameReadKind.FRAME)
        self.assertIs(result.frame.payload, image)
        self.assertEqual(result.frame.captured_at, 123.25)
        self.assertTrue(source.close())
        self.assertEqual(capture.release_count, 1)

    def test_failed_open_releases_capture_and_raises(self):
        capture = FakeCapture(0, opened=False)
        cv2 = FakeCV2(capture)
        with patch("multimodal_assistant.camera_source.import_module", return_value=cv2):
            with self.assertRaisesRegex(OSError, "could not open camera"):
                OpenCVCameraFrameSource(0)
        self.assertEqual(capture.release_count, 1)

    def test_failed_read_raises_and_close_is_idempotent(self):
        capture = FakeCapture(0, reads=[(False, None)])
        cv2 = FakeCV2(capture)
        with patch("multimodal_assistant.camera_source.import_module", return_value=cv2):
            source = OpenCVCameraFrameSource(0, clock=lambda: 5.0)
        with self.assertRaisesRegex(OSError, "camera frame read failed"):
            source.read(0.1)
        self.assertTrue(source.close())
        self.assertFalse(source.close())
        self.assertEqual(capture.release_count, 1)

    def test_invalid_index_and_timeout_are_rejected_without_opening_device(self):
        capture = FakeCapture(0)
        cv2 = FakeCV2(capture)
        with patch("multimodal_assistant.camera_source.import_module", return_value=cv2):
            with self.assertRaises(ValueError):
                OpenCVCameraFrameSource(True)
            source = OpenCVCameraFrameSource(0)
        with self.assertRaises(ValueError):
            source.read(0)
        self.assertEqual(cv2.open_calls, [(0, cv2.CAP_ANY)])
        source.close()

    def test_clock_must_be_monotonic_for_successful_frames(self):
        capture = FakeCapture(0, reads=[(True, object()), (True, object())])
        cv2 = FakeCV2(capture)
        times = iter([8.0, 7.0])
        with patch("multimodal_assistant.camera_source.import_module", return_value=cv2):
            source = OpenCVCameraFrameSource(0, clock=lambda: next(times))
        self.assertEqual(source.read(0.1).frame.captured_at, 8.0)
        with self.assertRaisesRegex(RuntimeError, "did not increase"):
            source.read(0.1)
        source.close()


if __name__ == "__main__":
    unittest.main()

