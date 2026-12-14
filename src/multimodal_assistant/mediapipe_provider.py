"""Optional CPU MediaPipe Hand Landmarker adapter.

Importing this module does not load MediaPipe or NumPy. Construct the provider
explicitly with a local model path to opt into those runtime dependencies.
"""

from importlib import import_module
import math
from pathlib import Path
from typing import Sequence

from .gestures import Landmark


class MediaPipeHandLandmarkerProvider:
    """Adapt BGR frames to MediaPipe VIDEO inference and normalized XY points."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        mediapipe_module: object | None = None,
        numpy_module: object | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"local Hand Landmarker model not found: {path}")

        self._mp = mediapipe_module or import_module("mediapipe")
        self._np = numpy_module or import_module("numpy")
        self._closed = False
        self._last_timestamp_ms: int | None = None

        tasks = self._mp.tasks
        options = tasks.vision.HandLandmarkerOptions(
            base_options=tasks.BaseOptions(
                model_asset_path=str(path),
                delegate=tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=tasks.vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self._landmarker = tasks.vision.HandLandmarker.create_from_options(options)

    def detect(self, frame: object, captured_at: float) -> Sequence[Sequence[Landmark]]:
        if self._closed:
            raise RuntimeError("landmarker provider is closed")
        if (
            not isinstance(captured_at, (int, float))
            or isinstance(captured_at, bool)
            or not math.isfinite(captured_at)
            or captured_at < 0
        ):
            raise ValueError("capture timestamp must be finite monotonic seconds")
        timestamp_ms = round(captured_at * 1000)
        if self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms:
            raise ValueError("capture timestamp must increase at millisecond resolution")

        image = self._np.asarray(frame)
        if (
            getattr(image, "ndim", None) != 3
            or image.shape[2] != 3
            or getattr(image, "dtype", None) != self._np.uint8
        ):
            raise ValueError("frame must be an HxWx3 uint8 BGR image")

        rgb = self._np.ascontiguousarray(image[..., ::-1])
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=rgb,
        )
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        hands = getattr(result, "hand_landmarks", None)
        if hands is None:
            raise ValueError("Hand Landmarker returned no hand_landmarks field")
        return tuple(
            tuple(Landmark(float(point.x), float(point.y)) for point in hand)
            for hand in hands
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._landmarker.close()
