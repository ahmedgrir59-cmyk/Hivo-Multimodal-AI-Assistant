"""Exact-match Egyptian Arabic text parser for three internal command intents."""

import math
import unicodedata

from .contracts import Event


class EgyptianTextCommandParser:
    """Parse only approved phrases; never executes or dispatches an event."""

    _INTENTS = {
        "اطلع": ("scroll_up", {"direction": "up"}),
        "اطلع فوق": ("scroll_up", {"direction": "up"}),
        "اسكرول لفوق": ("scroll_up", {"direction": "up"}),
        "انزل": ("scroll_down", {"direction": "down"}),
        "انزل تحت": ("scroll_down", {"direction": "down"}),
        "اسكرول لتحت": ("scroll_down", {"direction": "down"}),
        "الصفحة التالية": ("navigate_next", {"direction": "next"}),
        "الصفحة السابقة": ("navigate_previous", {"direction": "previous"}),
        "كبر": ("zoom_in", {"direction": "in"}),
        "صغر": ("zoom_out", {"direction": "out"}),
        "وقف": ("emergency_stop_request", {"request": "emergency_stop"}),
    }
    _QUOTE_MARKS = frozenset("\"'`“”‘’«»‹›„‟「」『』")
    _ALEF_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
    _TATWEEL = "ـ"
    _MAX_TEXT_LENGTH = 64

    def __init__(self) -> None:
        self._sequence = 0

    def parse(
        self,
        text: object,
        *,
        timestamp: float,
        session_id: str = "",
    ) -> Event | None:
        """Return an Event for an exact allowed phrase, otherwise no event.

        Timestamp is supplied by the caller (normally monotonic); no STT,
        command router, stop callback, or action executor is referenced here.
        """
        if not isinstance(text, str) or not self._valid_timestamp(timestamp):
            return None
        if not text or len(text) > self._MAX_TEXT_LENGTH:
            return None
        normalized = self._normalize(text)
        if normalized is None:
            return None
        intent_spec = self._INTENTS.get(normalized)
        if intent_spec is None:
            return None

        intent, slots = intent_spec
        self._sequence += 1
        try:
            return Event(
                event_id=f"text-command-{self._sequence}",
                source="egyptian_text_parser",
                type="command_intent",
                intent=intent,
                slots=slots,
                confidence=None,
                timestamp=timestamp,
                session_id=session_id,
            )
        except (TypeError, ValueError, OverflowError):
            self._sequence -= 1
            return None

    @classmethod
    def _normalize(cls, text: str) -> str | None:
        normalized = unicodedata.normalize("NFKC", text)
        if any(mark in normalized for mark in cls._QUOTE_MARKS):
            return None
        normalized = normalized.replace(cls._TATWEEL, "").translate(cls._ALEF_VARIANTS)
        normalized = "".join(
            char for char in normalized
            if unicodedata.category(char) != "Mn"
        )
        return " ".join(normalized.split())

    @staticmethod
    def _valid_timestamp(value: object) -> bool:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
        try:
            return math.isfinite(value) and value >= 0
        except (OverflowError, TypeError, ValueError):
            return False
