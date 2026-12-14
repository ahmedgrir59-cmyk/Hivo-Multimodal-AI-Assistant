"""Opt-in, still-image MediaPipe smoke; diagnostic only, with no OS adapter."""

from dataclasses import dataclass
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Callable, Sequence


_MAX_FIXTURE_BYTES = 10 * 1024 * 1024
_ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png"}
_PINNED_MODEL_SIZE = 7_819_105
_PINNED_MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


@dataclass(frozen=True)
class FixtureSmokeReport:
    hand_counts: tuple[int, int]
    landmark_counts: tuple[int, int]
    timestamps: tuple[float, float]
    outcome: str


def run_fixture_smoke(
    fixture_path: str | Path,
    expected_hands: int,
    *,
    project_root: str | Path | None = None,
    cv2_module: object | None = None,
    provider_factory: Callable[[Path], object] | None = None,
) -> FixtureSmokeReport:
    """Run a repeated VIDEO/CPU inference on one explicitly supplied fixture.

    Fixtures are restricted to ``testdata/mediapipe`` under the project root to
    avoid accidental use of personal paths. The source image remains in memory;
    this helper writes no images and has no desktop-input or routing dependency.
    """
    if (
        not isinstance(expected_hands, int)
        or isinstance(expected_hands, bool)
        or expected_hands not in (0, 1, 2)
    ):
        raise ValueError("expected_hands must be 0, 1, or 2")

    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    root = root.resolve()
    fixture_root = (root / "testdata" / "mediapipe").resolve()
    try:
        fixture_root.relative_to(root)
    except ValueError as exc:
        raise ValueError("resolved testdata/mediapipe folder must stay inside project") from exc
    fixture = Path(fixture_path).resolve()
    try:
        fixture.relative_to(fixture_root)
    except ValueError as exc:
        raise ValueError("fixture must be inside project testdata/mediapipe") from exc
    if fixture.suffix.lower() not in _ALLOWED_SUFFIXES:
        raise ValueError("fixture must be a JPG or PNG image")
    if not fixture.is_file():
        raise FileNotFoundError(f"fixture does not exist: {fixture}")
    size = fixture.stat().st_size
    if size <= 0 or size > _MAX_FIXTURE_BYTES:
        raise ValueError("fixture must be non-empty and at most 10 MiB")

    model_path = (root / "models-mediapipe" / "hand_landmarker.task").resolve()
    try:
        model_path.relative_to(root)
    except ValueError as exc:
        raise ValueError("resolved pinned model path must stay inside project") from exc
    if not model_path.is_file():
        raise FileNotFoundError("pinned local model missing: models-mediapipe/hand_landmarker.task")
    if model_path.stat().st_size != _PINNED_MODEL_SIZE:
        raise ValueError("local model size differs from the verified evaluation asset")
    model_digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if model_digest != _PINNED_MODEL_SHA256:
        raise ValueError("local model SHA-256 differs from the verified evaluation asset")

    if cv2_module is None:
        import cv2 as cv2_module  # type: ignore[no-redef]
    image = cv2_module.imread(str(fixture), cv2_module.IMREAD_COLOR)  # type: ignore[attr-defined]
    shape = getattr(image, "shape", ())
    if image is None or len(shape) != 3 or shape[2] != 3 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("fixture cannot decode as a non-empty BGR color image")

    if provider_factory is None:
        from .mediapipe_provider import MediaPipeHandLandmarkerProvider

        provider_factory = lambda path: MediaPipeHandLandmarkerProvider(path)

    provider = provider_factory(model_path)
    start = time.monotonic()
    timestamps = (start, start + 0.033)
    outputs: list[tuple[tuple[object, ...], ...]] = []
    try:
        for timestamp in timestamps:
            detections = provider.detect(image, timestamp)  # type: ignore[attr-defined]
            if detections is None:
                raise ValueError("provider returned an invalid detection result")
            outputs.append(tuple(tuple(hand) for hand in detections))
    finally:
        provider.close()  # type: ignore[attr-defined]

    hand_counts = tuple(len(result) for result in outputs)
    if hand_counts[0] != hand_counts[1]:
        raise ValueError("hand count changed across repeated still-image VIDEO frames")
    if hand_counts[0] != expected_hands:
        raise ValueError(f"expected {expected_hands} hands, observed {hand_counts[0]}")

    landmark_counts = tuple(sum(len(hand) for hand in result) for result in outputs)
    if expected_hands == 1:
        for result in outputs:
            points = result[0]
            if len(points) != 21 or not all(_finite_normalized_xy(point) for point in points):
                raise ValueError("each positive frame must return 21 finite normalized XY landmarks")
        outcome = "one_hand_21_finite_xy"
    elif expected_hands == 2:
        # This runner records detection only; it does not claim the downstream
        # GestureFramePipeline multi-hand fail-closed behavior was exercised.
        outcome = "two_hands_observed_no_dispatch"
    else:
        outcome = "blank_negative_no_hands"

    return FixtureSmokeReport(
        hand_counts=hand_counts,  # type: ignore[arg-type]
        landmark_counts=landmark_counts,  # type: ignore[arg-type]
        timestamps=timestamps,
        outcome=outcome,
    )


def _finite_normalized_xy(point: object) -> bool:
    try:
        x, y = getattr(point, "x"), getattr(point, "y")
        return (
            isinstance(x, (int, float)) and not isinstance(x, bool)
            and isinstance(y, (int, float)) and not isinstance(y, bool)
            and math.isfinite(x) and math.isfinite(y)
            and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
        )
    except (AttributeError, OverflowError, TypeError, ValueError):
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, help="one local project test fixture path")
    parser.add_argument("--expected-hands", required=True, type=int, choices=(0, 1, 2))
    args = parser.parse_args(argv)
    report = run_fixture_smoke(args.fixture, args.expected_hands)
    print(json.dumps({
        "hand_counts": report.hand_counts,
        "landmark_counts": report.landmark_counts,
        "timestamps_seconds": report.timestamps,
        "outcome": report.outcome,
        "dispatch": "none",
        "image_saved": False,
    }, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
