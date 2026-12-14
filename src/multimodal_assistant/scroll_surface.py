"""Bounded in-process scroll surface used by the application test path."""

import os

from .contracts import TargetLease


class AppOwnedScrollSurface:
    """A readable scroll position owned by this process, with no OS input path."""

    def __init__(
        self,
        target: TargetLease,
        *,
        initial_position: int = 50,
        min_position: int = 0,
        max_position: int = 100,
        initial_zoom: int = 100,
        min_zoom: int = 80,
        max_zoom: int = 160,
    ) -> None:
        if target.pid != os.getpid():
            raise ValueError("scroll surface target must belong to this process")
        if (
            not isinstance(min_position, int)
            or isinstance(min_position, bool)
            or not isinstance(max_position, int)
            or isinstance(max_position, bool)
            or min_position >= max_position
        ):
            raise ValueError("scroll surface bounds must be increasing integers")
        if (
            not isinstance(initial_position, int)
            or isinstance(initial_position, bool)
            or not min_position <= initial_position <= max_position
        ):
            raise ValueError("initial scroll position must be within the integer bounds")
        self._target = target
        self._position = initial_position
        self._min_position = min_position
        self._max_position = max_position
        if (
            not isinstance(min_zoom, int) or isinstance(min_zoom, bool)
            or not isinstance(max_zoom, int) or isinstance(max_zoom, bool)
            or min_zoom < 10 or min_zoom >= max_zoom
            or min_zoom % 10 or max_zoom % 10
        ):
            raise ValueError("zoom bounds must be increasing multiples of ten")
        if (
            not isinstance(initial_zoom, int) or isinstance(initial_zoom, bool)
            or not min_zoom <= initial_zoom <= max_zoom or initial_zoom % 10
        ):
            raise ValueError("initial zoom must be within the bounds in multiples of ten")
        self._zoom = initial_zoom
        self._min_zoom = min_zoom
        self._max_zoom = max_zoom

    def read_position(self, target: TargetLease) -> int | None:
        if target != self._target:
            return None
        return self._position

    def scroll_by(self, target: TargetLease, delta: int) -> bool:
        if target != self._target:
            return False
        if (
            not isinstance(delta, int)
            or isinstance(delta, bool)
            or delta == 0
            or not -10 <= delta <= 10
        ):
            return False
        next_position = min(self._max_position, max(self._min_position, self._position + delta))
        if next_position == self._position:
            return False
        self._position = next_position
        return True

    def navigate_by(self, target: TargetLease, delta: int) -> bool:
        if (
            target != self._target
            or not isinstance(delta, int)
            or isinstance(delta, bool)
            or delta not in (-1, 1)
        ):
            return False
        next_position = min(self._max_position, max(self._min_position, self._position + delta * 10))
        if next_position == self._position:
            return False
        self._position = next_position
        return True

    def zoom_by(self, target: TargetLease, delta: int) -> bool:
        if (
            target != self._target
            or not isinstance(delta, int)
            or isinstance(delta, bool)
            or delta not in (-10, 10)
        ):
            return False
        next_zoom = min(self._max_zoom, max(self._min_zoom, self._zoom + delta))
        if next_zoom == self._zoom:
            return False
        self._zoom = next_zoom
        return True

    def read_zoom(self, target: TargetLease) -> int | None:
        if target != self._target:
            return None
        return self._zoom
