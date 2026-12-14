"""Small caller that routes parsed text events through existing app contracts."""

from dataclasses import dataclass
from typing import Protocol

from .contracts import Command, CommandResult, Event, TargetLease
from .router import CommandRouter
from .text_command_parser import EgyptianTextCommandParser


class PauseablePipeline(Protocol):
    def pause(self) -> bool: ...


@dataclass(frozen=True)
class TextDispatchResult:
    event: Event | None
    command_result: CommandResult | None = None
    stop_requested: bool = False
    pipeline_paused: bool | None = None


class TextCommandRouter:
    """Translate the parser's closed intent set into the existing router path."""

    def __init__(
        self,
        parser: EgyptianTextCommandParser,
        router: CommandRouter,
        target: TargetLease,
        pipeline: PauseablePipeline,
        *,
        scroll_step: int = 2,
    ) -> None:
        if (
            not isinstance(scroll_step, int)
            or isinstance(scroll_step, bool)
            or not 1 <= scroll_step <= 10
        ):
            raise ValueError("scroll step must be an integer from 1 through 10")
        self._parser = parser
        self._router = router
        self._target = target
        self._pipeline = pipeline
        self._scroll_step = scroll_step

    def dispatch(
        self,
        text: object,
        *,
        timestamp: float,
        session_id: str = "",
    ) -> TextDispatchResult:
        """Parse text, enqueue one allowlisted scroll, or perform emergency stop."""
        event = self._parser.parse(text, timestamp=timestamp, session_id=session_id)
        if event is None:
            return TextDispatchResult(event=None)

        if event.intent == "emergency_stop_request":
            if event.slots.get("request") != "emergency_stop":
                return TextDispatchResult(event=event)
            # Preserve the established safety order: deny/drain before source teardown.
            self._router.emergency_disable()
            return TextDispatchResult(
                event=event,
                stop_requested=True,
                pipeline_paused=self._pipeline.pause(),
            )

        direction = event.slots.get("direction")
        if event.intent == "scroll_up" and direction == "up":
            delta = -self._scroll_step
        elif event.intent == "scroll_down" and direction == "down":
            delta = self._scroll_step
        else:
            return TextDispatchResult(event=event)

        command = Command(
            command_id=f"text-route-{event.event_id}",
            action="scroll_by",
            target_id=self._target.target_id,
            issued_at=event.timestamp,
            scroll_delta=delta,
        )
        return TextDispatchResult(event=event, command_result=self._router.submit(command))
