"""Synthetic text-to-router integration through the app-owned scroll surface."""

import os
import unittest

from multimodal_assistant.contracts import Command, CommandStatus, TargetLease
from multimodal_assistant.gesture_pipeline import (
    DiagnosticIntentSink,
    FrameReadKind,
    FrameReadResult,
    GestureFramePipeline,
)
from multimodal_assistant.gestures import GestureInterpreter
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.scroll_surface import AppOwnedScrollSurface
from multimodal_assistant.text_command_parser import EgyptianTextCommandParser
from multimodal_assistant.text_command_router import TextCommandRouter


class NoOpCaptionAdapter:
    def set_test_window_caption(self, _target, _caption):
        return True


class TestFrameSource:
    def __init__(self, on_close=None):
        self.on_close = on_close
        self.closed = False

    def read(self, _timeout_seconds):
        return FrameReadResult(FrameReadKind.TIMEOUT)

    def close(self):
        self.closed = True
        if self.on_close is not None:
            self.on_close()


class TestLandmarkProvider:
    def __init__(self):
        self.closed = False

    def detect(self, _frame):
        return None

    def close(self):
        self.closed = True


class TextCommandRouterIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.target = TargetLease("text-test-surface", os.getpid(), 1)
        self.surface = AppOwnedScrollSurface(self.target, initial_position=50)
        self.router = CommandRouter(
            self.target,
            NoOpCaptionAdapter(),
            scroll_surface=self.surface,
            dry_run=False,
            clock=lambda: self.now,
        )
        self.parser = EgyptianTextCommandParser()
        self.source = TestFrameSource()
        self.provider = TestLandmarkProvider()
        self.pipeline = GestureFramePipeline(
            source_factory=lambda: self.source,
            landmark_provider_factory=lambda: self.provider,
            interpreter=GestureInterpreter(DiagnosticIntentSink(), clock=lambda: self.now),
            diagnostic_sink=DiagnosticIntentSink(),
        )
        self.dispatcher = TextCommandRouter(
            self.parser,
            self.router,
            self.target,
            self.pipeline,
            scroll_step=2,
        )

    def tearDown(self):
        if self.pipeline.running:
            self.router.emergency_disable()
            self.pipeline.pause()

    def test_whitelisted_text_moves_the_real_app_owned_position_in_both_directions(self):
        self.pipeline.resume()

        up = self.dispatcher.dispatch("اطلع فوق", timestamp=self.now)
        self.assertEqual(up.command_result.status, CommandStatus.QUEUED)
        up_execution = self.router.process_pending()[0]
        self.assertEqual(up_execution.status, CommandStatus.SUCCEEDED)
        self.assertEqual(up_execution.observed_state, "48")
        self.assertEqual(self.surface.read_position(self.target), 48)

        down = self.dispatcher.dispatch("انزل تحت", timestamp=self.now)
        self.assertEqual(down.command_result.status, CommandStatus.QUEUED)
        down_execution = self.router.process_pending()[0]
        self.assertEqual(down_execution.status, CommandStatus.SUCCEEDED)
        self.assertEqual(down_execution.observed_state, "50")
        self.assertEqual(self.surface.read_position(self.target), 50)

    def test_ambiguous_or_quoted_text_never_reaches_the_scroll_surface(self):
        self.pipeline.resume()
        for text in ("ما تطلعش فوق", '"اطلع فوق"', "اطلع فوق وبعدين انزل تحت", "اطلع شوية"):
            with self.subTest(text=text):
                result = self.dispatcher.dispatch(text, timestamp=self.now)
                self.assertIsNone(result.event)
                self.assertIsNone(result.command_result)
                self.assertEqual(self.surface.read_position(self.target), 50)

    def test_stop_clears_pending_work_disables_before_pipeline_close_and_rejects_late_text(self):
        close_submit_status = []

        def submit_from_source_close():
            close_submit_status.append(self.router.submit(Command(
                command_id="source-close-late-scroll",
                action="scroll_by",
                target_id=self.target.target_id,
                issued_at=self.now,
                scroll_delta=2,
            )).status)

        self.source = TestFrameSource(on_close=submit_from_source_close)
        self.pipeline = GestureFramePipeline(
            source_factory=lambda: self.source,
            landmark_provider_factory=lambda: self.provider,
            interpreter=GestureInterpreter(DiagnosticIntentSink(), clock=lambda: self.now),
            diagnostic_sink=DiagnosticIntentSink(),
        )
        self.dispatcher = TextCommandRouter(
            self.parser, self.router, self.target, self.pipeline, scroll_step=2
        )
        self.pipeline.resume()
        queued = self.router.submit(Command(
            command_id="pending-before-stop",
            action="scroll_by",
            target_id=self.target.target_id,
            issued_at=self.now,
            scroll_delta=2,
        ))
        self.assertEqual(queued.status, CommandStatus.QUEUED)

        stopped = self.dispatcher.dispatch("وقّف", timestamp=self.now)
        self.assertTrue(stopped.stop_requested)
        self.assertTrue(stopped.pipeline_paused)
        self.assertEqual(close_submit_status, [CommandStatus.DISABLED])
        self.assertTrue(self.source.closed)
        self.assertTrue(self.provider.closed)
        self.assertFalse(self.pipeline.running)
        self.assertEqual(self.router.process_pending(), [])

        late = self.dispatcher.dispatch("انزل تحت", timestamp=self.now)
        self.assertEqual(late.command_result.status, CommandStatus.DISABLED)
        self.assertEqual(self.surface.read_position(self.target), 50)


if __name__ == "__main__":
    unittest.main()
