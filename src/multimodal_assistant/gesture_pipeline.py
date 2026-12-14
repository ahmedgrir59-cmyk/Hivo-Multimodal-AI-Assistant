"""Synchronous, injectable frame-to-gesture path with diagnostic-only output."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, Protocol, Sequence

from .gestures import GestureIntent, GestureInterpreter, Landmark, LandmarkSample


@dataclass(frozen=True)
class CapturedFrame:
    """A payload and its monotonic capture time, assigned by the frame source."""

    captured_at: float
    payload: object


class FrameReadKind(str, Enum):
    FRAME = "frame"
    END_OF_STREAM = "end_of_stream"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class FrameReadResult:
    kind: FrameReadKind
    frame: CapturedFrame | None = None


class FrameSource(Protocol):
    def read(self, timeout_seconds: float) -> FrameReadResult: ...

    def close(self) -> None: ...


class LandmarkProvider(Protocol):
    def detect(self, frame: object) -> Sequence[Sequence[Landmark]] | None: ...

    def close(self) -> None: ...


class DiagnosticIntentSink:
    """Record-only sink. Clearing it discards this session's pending diagnostics."""

    def __init__(self) -> None:
        self.intents: list[GestureIntent] = []

    def emit(self, intent: GestureIntent) -> None:
        self.intents.append(intent)

    def clear(self) -> None:
        self.intents.clear()


class PipelineStepStatus(str, Enum):
    FRAME_PROCESSED = "frame_processed"
    NO_HAND = "no_hand"
    MULTIPLE_HANDS = "multiple_hands"
    INVALID_FRAME = "invalid_frame"
    INVALID_LANDMARKS = "invalid_landmarks"
    TIMEOUT = "timeout"
    END_OF_STREAM = "end_of_stream"
    SOURCE_ERROR = "source_error"
    INFERENCE_ERROR = "inference_error"
    RESOURCE_CLEANUP_ERROR = "resource_cleanup_error"
    PAUSED = "paused"
    CLOSED = "closed"


class GestureFramePipeline:
    """Synchronously read one frame, infer landmarks, and interpret one hand.

    Sources and landmark providers are created per active session and closed on
    pause, terminal source/inference error, EOF, or context-manager exit. The
    source owns capture timestamps; this pipeline never substitutes processing
    time for capture time. The synchronous call cannot interrupt a source whose
    ``read(timeout_seconds)`` implementation ignores its timeout argument.
    """

    def __init__(
        self,
        *,
        source_factory: Callable[[], FrameSource],
        landmark_provider_factory: Callable[[], LandmarkProvider],
        interpreter: GestureInterpreter,
        diagnostic_sink: DiagnosticIntentSink,
        read_timeout_seconds: float = 0.1,
    ) -> None:
        if not math.isfinite(read_timeout_seconds) or read_timeout_seconds <= 0:
            raise ValueError("read timeout must be finite and positive")
        self._source_factory = source_factory
        self._provider_factory = landmark_provider_factory
        self._interpreter = interpreter
        self._sink = diagnostic_sink
        self._read_timeout_seconds = read_timeout_seconds
        self._source: FrameSource | None = None
        self._provider: LandmarkProvider | None = None
        self._running = False
        self._closed = False
        self._faulted = False

    @property
    def running(self) -> bool:
        return self._running

    def resume(self) -> None:
        """Start a fresh session; resuming after close is not allowed."""
        if self._closed:
            raise RuntimeError("pipeline is closed")
        if self._faulted:
            raise RuntimeError("pipeline cannot resume after resource cleanup failure")
        if self._running:
            raise RuntimeError("pipeline is already running")

        source: FrameSource | None = None
        provider: LandmarkProvider | None = None
        try:
            source = self._source_factory()
            provider = self._provider_factory()
        except Exception:
            provider_closed = self._close_resource(provider)
            source_closed = self._close_resource(source)
            if not (provider_closed and source_closed):
                self._faulted = True
            self._interpreter.pause()
            self._sink.clear()
            raise

        self._source = source
        self._provider = provider
        self._sink.clear()
        self._interpreter.activate()
        self._running = True

    def process_next(self) -> PipelineStepStatus:
        """Process at most one source result; no internal queue is used."""
        if self._closed:
            return PipelineStepStatus.CLOSED
        if not self._running or self._source is None or self._provider is None:
            return PipelineStepStatus.PAUSED

        source = self._source
        provider = self._provider
        try:
            read_result = source.read(self._read_timeout_seconds)
        except Exception:
            if not self._running or self._source is not source:
                return PipelineStepStatus.PAUSED
            return self._stop_with_status(PipelineStepStatus.SOURCE_ERROR)

        # pause()/close() can acknowledge while a source ignores its timeout
        # and blocks in read(). Discard that late frame before inference or
        # intent generation; the underlying read itself is not interruptible.
        if not self._running or self._source is not source or self._provider is not provider:
            return PipelineStepStatus.PAUSED

        if not isinstance(read_result, FrameReadResult):
            self._interpreter.process(None)
            return PipelineStepStatus.INVALID_FRAME
        if read_result.kind == FrameReadKind.TIMEOUT:
            self._interpreter.process(None)
            return PipelineStepStatus.TIMEOUT
        if read_result.kind == FrameReadKind.END_OF_STREAM:
            return self._stop_with_status(PipelineStepStatus.END_OF_STREAM)
        if read_result.kind != FrameReadKind.FRAME or not self._valid_frame(read_result.frame):
            self._interpreter.process(None)
            return PipelineStepStatus.INVALID_FRAME

        frame = read_result.frame
        assert frame is not None
        try:
            detections = provider.detect(frame.payload, frame.captured_at)
        except Exception:
            return self._stop_with_status(PipelineStepStatus.INFERENCE_ERROR)

        if not self._running or self._source is not source or self._provider is not provider:
            return PipelineStepStatus.PAUSED
        if detections is None:
            self._interpreter.process(None)
            return PipelineStepStatus.NO_HAND
        try:
            hands = tuple(detections)
        except TypeError:
            self._interpreter.process(None)
            return PipelineStepStatus.INVALID_LANDMARKS
        if not hands:
            self._interpreter.process(None)
            return PipelineStepStatus.NO_HAND
        if len(hands) > 1:
            self._interpreter.process(None)
            return PipelineStepStatus.MULTIPLE_HANDS

        try:
            landmarks = tuple(hands[0])
        except TypeError:
            self._interpreter.process(None)
            return PipelineStepStatus.INVALID_LANDMARKS
        if not self._valid_landmarks(landmarks):
            self._interpreter.process(None)
            return PipelineStepStatus.INVALID_LANDMARKS

        self._interpreter.process(LandmarkSample(frame.captured_at, landmarks))
        return PipelineStepStatus.FRAME_PROCESSED

    def pause(self) -> bool:
        """Stop the session, clear diagnostic outputs, and release both resources."""
        return self._release_session()

    def close(self) -> bool:
        """Permanently close this pipeline and release its active resources."""
        self._closed = True
        return self._release_session()

    def __enter__(self) -> "GestureFramePipeline":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    @staticmethod
    def _valid_frame(frame: CapturedFrame | None) -> bool:
        if (
            not isinstance(frame, CapturedFrame)
            or not isinstance(frame.captured_at, (int, float))
            or isinstance(frame.captured_at, bool)
        ):
            return False
        try:
            return math.isfinite(frame.captured_at) and frame.captured_at >= 0
        except (OverflowError, TypeError, ValueError):
            return False

    @staticmethod
    def _valid_landmarks(points: tuple[Landmark, ...]) -> bool:
        if len(points) != 21:
            return False
        try:
            return all(
                isinstance(point, Landmark)
                and isinstance(point.x, (int, float))
                and not isinstance(point.x, bool)
                and isinstance(point.y, (int, float))
                and not isinstance(point.y, bool)
                and math.isfinite(point.x)
                and math.isfinite(point.y)
                and 0.0 <= point.x <= 1.0
                and 0.0 <= point.y <= 1.0
                for point in points
            )
        except (OverflowError, TypeError, ValueError):
            return False

    @staticmethod
    def _close_resource(resource: object | None) -> bool:
        if resource is None:
            return True
        try:
            if resource.close() is False:  # type: ignore[attr-defined]
                return False
        except Exception:
            return False
        return True

    def _release_session(self) -> bool:
        self._running = False
        self._interpreter.pause()
        self._sink.clear()
        source, provider = self._source, self._provider
        self._source = None
        self._provider = None
        source_closed = self._close_resource(source)
        provider_closed = self._close_resource(provider)
        closed = source_closed and provider_closed
        if not closed:
            self._faulted = True
        return closed

    def _stop_with_status(self, status: PipelineStepStatus) -> PipelineStepStatus:
        if self._release_session():
            return status
        return PipelineStepStatus.RESOURCE_CLEANUP_ERROR
