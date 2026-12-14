"""Deterministic hand-pose interpreter emitting internal intents only."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, Protocol


class GestureIntentKind(str, Enum):
    MOVE_CURSOR = "move_cursor"
    LEFT_CLICK = "left_click"
    SCROLL = "scroll"
    PALETTE = "palette"


class ScrollDirection(str, Enum):
    UP = "up"
    DOWN = "down"


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float


@dataclass(frozen=True)
class LandmarkSample:
    timestamp: float
    landmarks: tuple[Landmark, ...] | None
    tracking_ok: bool = True


@dataclass(frozen=True)
class GestureIntent:
    kind: GestureIntentKind
    timestamp: float
    x: float | None = None
    y: float | None = None
    direction: ScrollDirection | None = None


@dataclass(frozen=True)
class GestureThresholds:
    finger_extension_margin: float = 0.025
    click_press_distance: float = 0.035
    click_release_distance: float = 0.065
    scroll_trigger_distance: float = 0.10
    move_emit_distance: float = 0.006
    smoothing_alpha: float = 0.40
    max_frame_age_seconds: float = 0.25
    max_inter_frame_gap_seconds: float = 0.30

    def __post_init__(self) -> None:
        numeric = (
            self.finger_extension_margin,
            self.click_press_distance,
            self.click_release_distance,
            self.scroll_trigger_distance,
            self.move_emit_distance,
            self.smoothing_alpha,
            self.max_frame_age_seconds,
            self.max_inter_frame_gap_seconds,
        )
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("gesture thresholds must be finite")
        if self.finger_extension_margin < 0:
            raise ValueError("finger extension margin cannot be negative")
        if not 0 <= self.click_press_distance < self.click_release_distance:
            raise ValueError("click thresholds must have press < release")
        if self.scroll_trigger_distance <= 0 or self.move_emit_distance <= 0:
            raise ValueError("movement thresholds must be positive")
        if not 0 < self.smoothing_alpha <= 1:
            raise ValueError("smoothing alpha must be in (0, 1]")
        if self.max_frame_age_seconds <= 0 or self.max_inter_frame_gap_seconds <= 0:
            raise ValueError("frame age and inter-frame gap limits must be positive")


class GestureIntentSink(Protocol):
    def emit(self, intent: GestureIntent) -> None: ...


class GestureInterpreter:
    """Deterministically translate 21 normalized XY points into internal intents."""

    _FINGERS = ((6, 8), (10, 12), (14, 16), (18, 20))

    def __init__(
        self,
        sink: GestureIntentSink,
        *,
        clock: Callable[[], float],
        thresholds: GestureThresholds = GestureThresholds(),
        enable_palette: bool = False,
    ) -> None:
        self._enable_palette = enable_palette
        self._fist_since = None
        self._fist_latched = False
        self._sink = sink
        self._clock = clock
        self._thresholds = thresholds
        self._active = False
        self._armed = False
        self._click_latched = False
        self._scroll_anchor_y: float | None = None
        self._scroll_latched = False
        self._scroll_context_active = False
        self._smoothed_move: tuple[float, float] | None = None
        self._last_emitted_move: tuple[float, float] | None = None
        self._last_timestamp: float | None = None

    @property
    def active(self) -> bool:
        return self._active

    def activate(self) -> None:
        """Explicitly activate; require open-hand neutral before output."""
        self._active = True
        self._last_timestamp = None
        self._reset_transitions()

    def pause(self) -> None:
        """Disable future output and clear transitions.

        Callers must also cancel any intents already queued downstream; the
        interpreter cannot revoke an intent previously emitted to its sink.
        """
        self._active = False
        self._reset_transitions()

    def process(self, sample: LandmarkSample | None) -> None:
        if not self._active:
            return
        if sample is None:
            self._reset_transitions()
            return

        timestamp = sample.timestamp
        if not math.isfinite(timestamp) or timestamp < 0:
            self._reset_transitions()
            return
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            self._reset_transitions()
            return

        now = self._clock()
        if not math.isfinite(now) or timestamp > now:
            self._reset_transitions()
            return
        if (
            self._last_timestamp is not None
            and timestamp - self._last_timestamp > self._thresholds.max_inter_frame_gap_seconds
        ):
            self._last_timestamp = timestamp
            self._reset_transitions()
            return
        self._last_timestamp = timestamp
        if now - timestamp > self._thresholds.max_frame_age_seconds:
            self._reset_transitions()
            return
        if not sample.tracking_ok or not self._valid_landmarks(sample.landmarks):
            self._reset_transitions()
            return

        points = sample.landmarks
        assert points is not None
        pinch_distance = self._distance(points[4], points[8])

        extended = tuple(
            points[tip].y < points[pip].y - self._thresholds.finger_extension_margin
            for pip, tip in self._FINGERS
        )
        if self._enable_palette and self._armed and not any(extended) and pinch_distance >= self._thresholds.click_release_distance:
            if self._fist_since is None:
                self._fist_since = timestamp
            elif not self._fist_latched and timestamp-self._fist_since >= .8:
                self._emit(GestureIntent(GestureIntentKind.PALETTE, timestamp))
                self._fist_latched = True
            self._clear_pose_state()
            return
        self._fist_since = None
        self._fist_latched = False
        if all(extended) and pinch_distance >= self._thresholds.click_release_distance:
            self._armed = True
            self._scroll_context_active = False
            self._click_latched = False
            self._clear_pose_state()
            return
        if not self._armed:
            return

        if self._click_latched:
            if pinch_distance < self._thresholds.click_release_distance:
                return
            self._click_latched = False

        if extended == (True, True, False, False):
            self._scroll_context_active = True
            if pinch_distance <= self._thresholds.click_press_distance:
                self._clear_scroll_state()
                return
            self._process_scroll(points[0].y, timestamp)
            self._smoothed_move = None
            self._last_emitted_move = None
            return

        if pinch_distance <= self._thresholds.click_press_distance:
            if self._scroll_context_active:
                self._clear_pose_state()
                return
            self._emit(GestureIntent(GestureIntentKind.LEFT_CLICK, timestamp))
            self._click_latched = True
            self._clear_pose_state()
            return
        self._clear_scroll_state()

        if extended == (True, False, False, False):
            self._process_move(points[8].x, points[8].y, timestamp)
            return
        self._smoothed_move = None
        self._last_emitted_move = None

    def _valid_landmarks(self, points: tuple[Landmark, ...] | None) -> bool:
        if points is None or len(points) != 21:
            return False
        return all(
            isinstance(point, Landmark)
            and math.isfinite(point.x)
            and math.isfinite(point.y)
            and 0.0 <= point.x <= 1.0
            and 0.0 <= point.y <= 1.0
            for point in points
        )

    @staticmethod
    def _distance(first: Landmark, second: Landmark) -> float:
        return math.hypot(first.x - second.x, first.y - second.y)

    def _process_move(self, x: float, y: float, timestamp: float) -> None:
        alpha = self._thresholds.smoothing_alpha
        if self._smoothed_move is None:
            smoothed = (x, y)
        else:
            old_x, old_y = self._smoothed_move
            smoothed = (old_x + alpha * (x - old_x), old_y + alpha * (y - old_y))
        self._smoothed_move = smoothed
        if self._last_emitted_move is None or self._distance(
            Landmark(*self._last_emitted_move), Landmark(*smoothed)
        ) >= self._thresholds.move_emit_distance:
            self._emit(GestureIntent(GestureIntentKind.MOVE_CURSOR, timestamp, x=smoothed[0], y=smoothed[1]))
            self._last_emitted_move = smoothed

    def _process_scroll(self, wrist_y: float, timestamp: float) -> None:
        if self._scroll_anchor_y is None:
            self._scroll_anchor_y = wrist_y
            self._scroll_latched = False
            return
        if self._scroll_latched:
            return
        delta = self._scroll_anchor_y - wrist_y
        if delta >= self._thresholds.scroll_trigger_distance:
            self._emit(GestureIntent(GestureIntentKind.SCROLL, timestamp, direction=ScrollDirection.UP))
            self._scroll_latched = True
        elif delta <= -self._thresholds.scroll_trigger_distance:
            self._emit(GestureIntent(GestureIntentKind.SCROLL, timestamp, direction=ScrollDirection.DOWN))
            self._scroll_latched = True

    def _emit(self, intent: GestureIntent) -> None:
        self._sink.emit(intent)

    def _clear_scroll_state(self) -> None:
        self._scroll_anchor_y = None
        self._scroll_latched = False

    def _clear_pose_state(self) -> None:
        self._clear_scroll_state()
        self._smoothed_move = None
        self._last_emitted_move = None

    def _reset_transitions(self) -> None:
        self._fist_since = None
        self._fist_latched = False
        self._armed = False
        self._click_latched = False
        self._scroll_context_active = False
        self._clear_pose_state()
