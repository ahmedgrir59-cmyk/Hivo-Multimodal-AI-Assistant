"""Bounded, fail-closed command queue for the owned-window test action."""

from collections import deque
import math
import threading
import time
from typing import Callable, Protocol

from .contracts import Command, CommandResult, CommandStatus, TargetLease


class WindowCaptionPort(Protocol):
    def set_test_window_caption(self, target: TargetLease, caption: str) -> bool: ...


class ScrollSurfacePort(Protocol):
    def scroll_by(self, target: TargetLease, delta: int) -> bool: ...

    def read_position(self, target: TargetLease) -> int | None: ...

    def navigate_by(self, target: TargetLease, delta: int) -> bool: ...

    def zoom_by(self, target: TargetLease, delta: int) -> bool: ...

    def read_zoom(self, target: TargetLease) -> int | None: ...


class CommandRouter:
    """Single-command-step executor; emergency disable waits for one bounded Win32 call."""

    ALLOWED_ACTIONS = frozenset({"set_test_window_caption", "scroll_by", "navigate_by", "zoom_by"})

    def __init__(
        self,
        target: TargetLease,
        adapter: WindowCaptionPort,
        *,
        scroll_surface: ScrollSurfacePort | None = None,
        dry_run: bool = True,
        clock: Callable[[], float] = time.monotonic,
        max_age_seconds: float = 2.0,
        queue_limit: int = 16,
    ) -> None:
        if (type(max_age_seconds) not in (float, int) or not math.isfinite(max_age_seconds) or max_age_seconds <= 0
                or type(queue_limit) is not int or not 1 <= queue_limit <= 4096):
            raise ValueError("age must be finite and positive; queue limit must be 1–4096")
        self._target = target
        self._adapter = adapter
        self._scroll_surface = scroll_surface
        self._dry_run = dry_run
        self._clock = clock
        self._max_age = max_age_seconds
        self._queue: deque[Command] = deque()
        self._queue_limit = queue_limit
        self._disabled = False
        # Bounded replay protection for IDs throughout the command lifetime.
        self._recent_ids: dict[str, float] = {}
        self._id_limit = max(256, queue_limit * 16)
        self._lock = threading.RLock()

    def submit(self, command: Command) -> CommandResult:
        with self._lock:
            if self._disabled:
                return CommandResult(command.command_id, CommandStatus.DISABLED, "emergency-disabled")
            if len(self._queue) >= self._queue_limit:
                return CommandResult(command.command_id, CommandStatus.REJECTED, "queue-full")
            now = self._clock()
            if command.issued_at > now:
                return CommandResult(command.command_id, CommandStatus.REJECTED, "future-command")
            for identity, expiry in tuple(self._recent_ids.items()):
                if expiry < now:
                    del self._recent_ids[identity]
            if command.command_id in self._recent_ids or any(c.command_id == command.command_id for c in self._queue):
                return CommandResult(command.command_id, CommandStatus.REJECTED, "duplicate-command-id")
            if len(self._recent_ids) >= self._id_limit:
                return CommandResult(command.command_id, CommandStatus.REJECTED, "command-id-ledger-full")
            self._recent_ids[command.command_id] = now + self._max_age
            self._queue.append(command)
            return CommandResult(command.command_id, CommandStatus.QUEUED, "accepted-for-validation")

    def emergency_disable(self) -> None:
        with self._lock:
            self._disabled = True
            self._queue.clear()

    def process_pending(self) -> list[CommandResult]:
        with self._lock:
            if self._disabled or not self._queue:
                return []
            # Process one bounded operation per call so emergency_disable can
            # clear remaining work between operations.
            command = self._queue.popleft()
            return [self._execute(command)]

    def _execute(self, command: Command) -> CommandResult:
        if self._disabled:
            return CommandResult(command.command_id, CommandStatus.DISABLED, "emergency-disabled")
        if command.action not in self.ALLOWED_ACTIONS:
            return CommandResult(command.command_id, CommandStatus.REJECTED, "action-not-allowlisted")
        if command.target_id != self._target.target_id:
            return CommandResult(command.command_id, CommandStatus.REJECTED, "target-id-mismatch")
        now = self._clock()
        if command.issued_at > now or now - command.issued_at > self._max_age:
            return CommandResult(command.command_id, CommandStatus.REJECTED, "stale-command")
        if self._dry_run:
            return CommandResult(command.command_id, CommandStatus.DRY_RUN, "dry-run; state-not-read-back", None)
        if command.action in {"scroll_by", "navigate_by", "zoom_by"}:
            if self._scroll_surface is None:
                return CommandResult(command.command_id, CommandStatus.FAILED, "app-surface-unavailable")
            try:
                if command.action == "scroll_by":
                    delta = command.scroll_delta
                    read = self._scroll_surface.read_position
                    change = self._scroll_surface.scroll_by
                    reason = "scroll-position-updated"
                    expected = delta
                elif command.action == "navigate_by":
                    delta = command.navigation_delta
                    read = self._scroll_surface.read_position
                    change = self._scroll_surface.navigate_by
                    reason = "page-position-updated"
                    expected = None if delta is None else delta * 10
                else:
                    delta = command.zoom_delta
                    read = self._scroll_surface.read_zoom
                    change = self._scroll_surface.zoom_by
                    reason = "zoom-level-updated"
                    expected = delta
                before = read(self._target)
                if type(before) is not int or expected is None:
                    return CommandResult(command.command_id, CommandStatus.FAILED, f"{command.action}-state-unavailable-before-action")
                changed = change(self._target, delta)
                if changed is not True:
                    return CommandResult(command.command_id, CommandStatus.FAILED, f"{command.action}-boundary-or-validation-failed")
                state = read(self._target)
                if type(state) is not int:
                    return CommandResult(command.command_id, CommandStatus.FAILED, f"{command.action}-state-unavailable-after-action")
                # A boundary can clip the requested distance but cannot reverse
                # the direction or move farther than the requested operation.
                observed_delta = state - before
                if not (0 < observed_delta * expected and abs(observed_delta) <= abs(expected)):
                    return CommandResult(command.command_id, CommandStatus.FAILED, f"{command.action}-postcondition-mismatch", str(state))
            except Exception as exc:
                return CommandResult(command.command_id, CommandStatus.FAILED, f"app-surface-error:{type(exc).__name__}")
            return CommandResult(
                command.command_id,
                CommandStatus.SUCCEEDED,
                reason,
                str(state),
            )
        try:
            if command.caption is None:
                return CommandResult(command.command_id, CommandStatus.REJECTED, "caption-input-required")
            changed = self._adapter.set_test_window_caption(self._target, command.caption)
        except Exception as exc:
            return CommandResult(command.command_id, CommandStatus.FAILED, f"adapter-error:{type(exc).__name__}")
        if not changed:
            return CommandResult(command.command_id, CommandStatus.FAILED, "window-validation-or-operation-failed")
        return CommandResult(
            command.command_id,
            CommandStatus.SUCCEEDED,
            "caption-api-call-succeeded; state-not-read-back",
            None,
        )
