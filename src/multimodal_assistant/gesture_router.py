"""Narrow gesture-to-router adapter for scroll intents only."""

from .contracts import Command, CommandResult, TargetLease
from .gestures import GestureIntent, GestureIntentKind, ScrollDirection
from .router import CommandRouter


class ScrollIntentCommandSink:
    """Translate SCROLL intents into bounded router commands; ignore other intents."""

    def __init__(self, router: CommandRouter, target: TargetLease, *, step: int = 2) -> None:
        if not isinstance(step, int) or isinstance(step, bool) or not 1 <= step <= 10:
            raise ValueError("scroll step must be an integer from 1 through 10")
        self._router = router
        self._target = target
        self._step = step
        self._sequence = 0
        self._last_result: CommandResult | None = None

    @property
    def last_result(self) -> CommandResult | None:
        return self._last_result

    def emit(self, intent: GestureIntent) -> CommandResult | None:
        if intent.kind != GestureIntentKind.SCROLL:
            return None
        if intent.direction == ScrollDirection.UP:
            delta = -self._step
        elif intent.direction == ScrollDirection.DOWN:
            delta = self._step
        else:
            return None
        self._sequence += 1
        command = Command(
            command_id=f"gesture-scroll-{self._sequence}",
            action="scroll_by",
            target_id=self._target.target_id,
            issued_at=intent.timestamp,
            scroll_delta=delta,
        )
        self._last_result = self._router.submit(command)
        return self._last_result
