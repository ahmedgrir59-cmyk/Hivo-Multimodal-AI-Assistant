"""Explicit opt-in OpenCV camera source for GestureFramePipeline.

Constructing this class is the opt-in boundary: it imports OpenCV and opens the
requested camera. Importing this module has no device or heavy-dependency side
effects. OpenCV VideoCapture.read() is synchronous; the timeout argument from
FrameSource is validated but cannot interrupt a backend read that blocks.
"""

from importlib import import_module
import math
import time
from typing import Callable

from .gesture_pipeline import CapturedFrame, FrameReadKind, FrameReadResult


class OpenCVCameraFrameSource:
    """Read BGR frames from one explicitly selected local camera index.

    The source must be created, read, and closed on the same thread. This keeps
    the native VideoCapture lifecycle serialized. ``captured_at`` is sampled
    from a monotonic clock immediately after each successful read; OpenCV does
    not expose a trustworthy hardware capture timestamp through this adapter.
    """

    def __init__(
        self,
        camera_index: int,
        *,
        backend: int | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        cv2_module: object | None = None,
    ) -> None:
        if not isinstance(camera_index, int) or isinstance(camera_index, bool) or camera_index < 0:
            raise ValueError("camera index must be a non-negative integer")
        if width is not None and (not isinstance(width, int) or isinstance(width, bool) or width <= 0):
            raise ValueError("width must be a positive integer")
        if height is not None and (not isinstance(height, int) or isinstance(height, bool) or height <= 0):
            raise ValueError("height must be a positive integer")
        if fps is not None and (
            not isinstance(fps, (int, float)) or isinstance(fps, bool)
            or not math.isfinite(fps) or fps <= 0
        ):
            raise ValueError("fps must be finite and positive")
        if not callable(clock):
            raise ValueError("clock must be callable")

        self._owner_thread = __import__("threading").get_ident()
        self._clock = clock
        self._last_timestamp: float | None = None
        self._closed = False
        cv2 = cv2_module if cv2_module is not None else import_module("cv2")
        self._cv2 = cv2
        selected_backend = cv2.CAP_ANY if backend is None else backend
        capture = cv2.VideoCapture(camera_index, selected_backend)
        self._capture = capture
        try:
            if not capture.isOpened():
                raise OSError(f"could not open camera index {camera_index}")
            if width is not None:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height is not None:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps is not None:
                capture.set(cv2.CAP_PROP_FPS, float(fps))
        except Exception:
            self.close()
            raise

    def read(self, timeout_seconds: float) -> FrameReadResult:
        self._check_owner_thread()
        if self._closed:
            raise RuntimeError("camera source is closed")
        if (
            not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout must be finite and positive")

        # VideoCapture.read() has no portable cancellation/deadline contract.
        # The pipeline's timeout cannot interrupt a native backend read.
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise OSError("camera frame read failed")
        timestamp = self._clock()
        if (
            not isinstance(timestamp, (int, float))
            or isinstance(timestamp, bool)
            or not math.isfinite(timestamp)
            or timestamp < 0
        ):
            raise RuntimeError("camera clock returned an invalid timestamp")
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            raise RuntimeError("camera monotonic timestamp did not increase")
        self._last_timestamp = float(timestamp)
        return FrameReadResult(FrameReadKind.FRAME, CapturedFrame(float(timestamp), frame))

    def close(self) -> bool:
        self._check_owner_thread()
        if self._closed:
            return False
        self._closed = True
        self._capture.release()
        return True

    def _check_owner_thread(self) -> None:
        if __import__("threading").get_ident() != self._owner_thread:
            raise RuntimeError("camera source must be used on its creating thread")
