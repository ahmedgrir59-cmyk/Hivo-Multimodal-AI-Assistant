"""Tests for the exact-match Egyptian text command parser."""

import unittest

from multimodal_assistant.contracts import Event
from multimodal_assistant.text_command_parser import EgyptianTextCommandParser


class EgyptianTextCommandParserTests(unittest.TestCase):
    def setUp(self):
        self.parser = EgyptianTextCommandParser()

    def test_only_approved_short_phrases_map_to_the_three_internal_intents(self):
        cases = (
            ("اطلع", "scroll_up"),
            ("اطلع فوق", "scroll_up"),
            ("إِطْلَعْ", "scroll_up"),
            ("اسكرول لفوق", "scroll_up"),
            ("اسكرول   لفوق", "scroll_up"),
            ("انزل", "scroll_down"),
            ("انزل تحت", "scroll_down"),
            ("اسكرول لتحت", "scroll_down"),
            ("وقف", "emergency_stop_request"),
            ("وقّف", "emergency_stop_request"),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                event = self.parser.parse(text, timestamp=12.5)
                self.assertIsInstance(event, Event)
                self.assertEqual(event.intent, expected)
                self.assertEqual(event.source, "egyptian_text_parser")
                self.assertEqual(event.type, "command_intent")
                self.assertEqual(event.timestamp, 12.5)
                self.assertIsNone(event.confidence)

    def test_exact_page_navigation_and_zoom_phrases_are_accepted(self):
        cases = (
            ("الصفحة التالية", "navigate_next"),
            ("الصفحة السابقة", "navigate_previous"),
            ("كبر", "zoom_in"),
            ("صغر", "zoom_out"),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(self.parser.parse(text, timestamp=12.5).intent, expected)

    def test_exact_match_boundaries_reject_substrings_and_unknown_synonyms(self):
        for text in ("اطلعي", "اطلعمرة", "انزلوا", "فوق", "تحت", "اسكرول", "scroll up"):
            with self.subTest(text=text):
                self.assertIsNone(self.parser.parse(text, timestamp=1.0))

    def test_negation_quotes_dialogue_and_compound_sentences_never_emit_events(self):
        rejected = (
            "ما تنزلش",
            "مش اطلع",
            "بلاش انزل",
            "ما تطلعش",
            '"اطلع"',
            "'انزل'",
            "«وقف»",
            "اطلع؟",
            "ممكن انزل؟",
            "عايز اطلع",
            "اطلع وبعدين انزل",
            "انزل واطلع",
            "وقف الفيديو",
            "اطلع شوية",
        )
        for text in rejected:
            with self.subTest(text=text):
                self.assertIsNone(self.parser.parse(text, timestamp=2.0))

    def test_stop_is_an_explicit_request_event_not_a_command_or_callback(self):
        event = self.parser.parse("وقف", timestamp=3.0)

        self.assertIsInstance(event, Event)
        self.assertEqual(event.intent, "emergency_stop_request")
        self.assertEqual(event.slots["request"], "emergency_stop")
        self.assertNotIn("command_id", event.slots)

    def test_invalid_text_or_timestamp_returns_no_event(self):
        for text in (None, 1, "", "   "):
            with self.subTest(text=text):
                self.assertIsNone(self.parser.parse(text, timestamp=1.0))
        for timestamp in (True, -1.0, float("nan"), float("inf")):
            with self.subTest(timestamp=timestamp):
                self.assertIsNone(self.parser.parse("اطلع", timestamp=timestamp))


if __name__ == "__main__":
    unittest.main()
