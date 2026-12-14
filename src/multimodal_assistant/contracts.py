"""Small immutable contracts shared by internal event and command routing."""

from dataclasses import dataclass, field
from enum import Enum
import math
from types import MappingProxyType
from typing import Any, Mapping


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


class CommandStatus(str, Enum):
    QUEUED = "queued"
    DRY_RUN = "dry_run"
    REJECTED = "rejected"
    DISABLED = "disabled"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class Event:
    event_id: str
    source: str
    type: str
    intent: str
    slots: Mapping[str, Any] = field(default_factory=dict)
    confidence: float | None = None
    timestamp: float = 0.0
    target_id: str | None = None
    session_id: str = ""

    def __post_init__(self) -> None:
        if not self.event_id or not self.source or not self.type or not self.intent:
            raise ValueError("event identity, source, type and intent are required")
        if not math.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("timestamp must be monotonic and non-negative")
        if self.confidence is not None and (
            not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0
        ):
            raise ValueError("confidence must be between 0 and 1")
        object.__setattr__(self, "slots", _freeze(dict(self.slots)))


@dataclass(frozen=True)
class TargetLease:
    """Ephemeral identity for the single test window the process owns."""

    target_id: str
    pid: int
    hwnd: int

    def __post_init__(self) -> None:
        if not self.target_id or self.pid <= 0 or self.hwnd <= 0:
            raise ValueError("target identity, positive PID and HWND are required")


@dataclass(frozen=True)
class Command:
    command_id: str
    action: str
    target_id: str
    issued_at: float
    caption: str | None = None
    scroll_delta: int | None = None
    navigation_delta: int | None = None
    zoom_delta: int | None = None

    def __post_init__(self) -> None:
        if not self.command_id or not self.action or not self.target_id:
            raise ValueError("command identity, action and target are required")
        if not math.isfinite(self.issued_at) or self.issued_at < 0:
            raise ValueError("issued_at must be monotonic and non-negative")
        if self.caption is not None and (not self.caption or "\x00" in self.caption):
            raise ValueError("caption must be non-empty and contain no NUL")
        if self.scroll_delta is not None and (
            not isinstance(self.scroll_delta, int)
            or isinstance(self.scroll_delta, bool)
            or self.scroll_delta == 0
            or not -10 <= self.scroll_delta <= 10
        ):
            raise ValueError("scroll_delta must be a non-zero integer from -10 through 10")
        if self.navigation_delta is not None and (
            not isinstance(self.navigation_delta, int)
            or isinstance(self.navigation_delta, bool)
            or self.navigation_delta not in (-1, 1)
        ):
            raise ValueError("navigation_delta must be -1 or 1")
        if self.zoom_delta is not None and (
            not isinstance(self.zoom_delta, int)
            or isinstance(self.zoom_delta, bool)
            or self.zoom_delta not in (-10, 10)
        ):
            raise ValueError("zoom_delta must be -10 or 10")
        inputs = sum(value is not None for value in (
            self.caption, self.scroll_delta, self.navigation_delta, self.zoom_delta
        ))
        if inputs > 1:
            raise ValueError("a command cannot combine action payloads")
        if self.action == "set_test_window_caption" and self.caption is None:
            raise ValueError("caption action requires caption input")
        required_inputs = {
            "scroll_by": self.scroll_delta,
            "navigate_by": self.navigation_delta,
            "zoom_by": self.zoom_delta,
        }
        if self.action in required_inputs and required_inputs[self.action] is None:
            raise ValueError(f"{self.action} action requires its matching input")
        if self.action == "set_test_window_caption" and inputs != 1:
            raise ValueError("caption action requires only caption input")
        if self.action in required_inputs and inputs != 1:
            raise ValueError(f"{self.action} action requires only its matching input")


@dataclass(frozen=True)
class CommandResult:
    command_id: str
    status: CommandStatus
    reason: str
    observed_state: str | None = None
