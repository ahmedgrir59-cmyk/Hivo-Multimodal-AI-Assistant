"""Deterministic fake-endpoint safety tests for the Vosk diagnostic runner."""

import os
import unittest

from multimodal_assistant.contracts import CommandStatus, TargetLease
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.scroll_surface import AppOwnedScrollSurface
from multimodal_assistant.text_command_parser import EgyptianTextCommandParser
from multimodal_assistant.text_command_router import TextCommandRouter
from scripts.vosk_segment_diagnostic import dispatch_vosk_results


class NoOpCaptionAdapter:
    def set_test_window_caption(self, _target, _caption):
        return True


class PausedPipeline:
    def __init__(self):
        self.pause_calls = 0

    def pause(self):
        self.pause_calls += 1
        return True


class RecordingDispatcher:
    def __init__(self, dispatcher):
        self.dispatcher = dispatcher
        self.received = []

    def dispatch(self, text, *, timestamp):
        self.received.append(text)
        return self.dispatcher.dispatch(text, timestamp=timestamp)


class VoskSegmentDispatchTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.target = TargetLease("segment-test", os.getpid(), 1)
        self.surface = AppOwnedScrollSurface(self.target, initial_position=50)
        self.router = CommandRouter(
            self.target,
            NoOpCaptionAdapter(),
            scroll_surface=self.surface,
            dry_run=False,
            clock=lambda: self.now,
        )
        self.pipeline = PausedPipeline()
        inner = TextCommandRouter(
            EgyptianTextCommandParser(), self.router, self.target, self.pipeline
        )
        self.dispatcher = RecordingDispatcher(inner)

    def test_completed_segment_is_not_lost_when_eof_final_is_empty(self):
        outcome = dispatch_vosk_results(
            ["انزل تحت"], "", self.dispatcher, timestamp=self.now
        )

        self.assertEqual(outcome.transcript, "انزل تحت")
        self.assertEqual(outcome.rejection_reason, None)
        self.assertEqual(self.dispatcher.received, ["انزل تحت"])
        self.assertEqual(outcome.dispatch_result.command_result.status, CommandStatus.QUEUED)
        executed = self.router.process_pending()[0]
        self.assertEqual(executed.status, CommandStatus.SUCCEEDED)
        self.assertEqual(self.surface.read_position(self.target), 52)

    def test_multiple_completed_segments_are_rejected_before_dispatch(self):
        outcome = dispatch_vosk_results(
            ["انزل", "تحت"], "", self.dispatcher, timestamp=self.now
        )

        self.assertIsNone(outcome.transcript)
        self.assertEqual(outcome.rejection_reason, "multiple-completed-segments")
        self.assertEqual(self.dispatcher.received, [])
        self.assertEqual(self.router.process_pending(), [])
        self.assertEqual(self.surface.read_position(self.target), 50)

    def test_one_segment_and_eof_tail_are_sent_as_one_complete_transcript(self):
        outcome = dispatch_vosk_results(
            ["انزل"], "تحت", self.dispatcher, timestamp=self.now
        )

        self.assertEqual(outcome.transcript, "انزل تحت")
        self.assertEqual(self.dispatcher.received, ["انزل تحت"])
        executed = self.router.process_pending()[0]
        self.assertEqual(executed.status, CommandStatus.SUCCEEDED)
        self.assertEqual(self.surface.read_position(self.target), 52)

    def test_non_whitelisted_complete_transcript_reaches_exact_parser_but_not_router(self):
        outcome = dispatch_vosk_results(
            ["ما تطلعش فوق"], "", self.dispatcher, timestamp=self.now
        )

        self.assertEqual(outcome.transcript, "ما تطلعش فوق")
        self.assertEqual(self.dispatcher.received, ["ما تطلعش فوق"])
        self.assertIsNone(outcome.dispatch_result.event)
        self.assertIsNone(outcome.dispatch_result.command_result)
        self.assertEqual(self.router.process_pending(), [])
        self.assertEqual(self.surface.read_position(self.target), 50)

    def test_empty_segment_with_eof_tail_is_rejected_as_ambiguous(self):
        outcome = dispatch_vosk_results(
            [""], "انزل تحت", self.dispatcher, timestamp=self.now
        )

        self.assertIsNone(outcome.transcript)
        self.assertEqual(outcome.rejection_reason, "empty-completed-segment")
        self.assertEqual(self.dispatcher.received, [])
        self.assertEqual(self.surface.read_position(self.target), 50)


if __name__ == "__main__":
    unittest.main()
