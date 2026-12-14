"""Synthetic gesture-to-router tests over an in-process app-owned surface."""

import os
import unittest

from multimodal_assistant.contracts import Command, CommandStatus, TargetLease
from multimodal_assistant.gesture_pipeline import (
    CapturedFrame,
    DiagnosticIntentSink,
    FrameReadKind,
    FrameReadResult,
    GestureFramePipeline,
    PipelineStepStatus,
)
from multimodal_assistant.gesture_router import ScrollIntentCommandSink
from multimodal_assistant.gestures import (
    GestureIntent,
    GestureIntentKind,
    GestureInterpreter,
    Landmark,
    ScrollDirection,
)
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.scroll_surface import AppOwnedScrollSurface


def landmarks(pose, wrist_y=0.75):
    points = [Landmark(0.5, 0.5) for _ in range(21)]
    points[0] = Landmark(0.5, wrist_y)
    extended = {
        "open": {8, 12, 16, 20},
        "scroll": {8, 12},
    }[pose]
    for pip, tip, x in ((6, 8, 0.45), (10, 12, 0.53), (14, 16, 0.61), (18, 20, 0.69)):
        points[pip] = Landmark(x, wrist_y - 0.20)
        points[tip] = Landmark(x, wrist_y - (0.44 if tip in extended else 0.05))
    points[4] = Landmark(0.93, wrist_y - 0.12)
    return tuple(points)


class ScriptedSource:
    def __init__(self, results):
        self.results = list(results)
        self.closed = False

    def read(self, _timeout_seconds):
        return self.results.pop(0)

    def close(self):
        self.closed = True


class ScriptedProvider:
    def __init__(self, hands_by_frame):
        self.hands_by_frame = list(hands_by_frame)
        self.closed = False

    def detect(self, _frame, _captured_at):
        return self.hands_by_frame.pop(0)

    def close(self):
        self.closed = True


class RecordingScrollSink:
    """Record adapter results while delegating translation to production code."""

    def __init__(self, sink):
        self.sink = sink
        self.results = []

    def emit(self, intent):
        result = self.sink.emit(intent)
        if result is not None:
            self.results.append(result)
        return result


class ScrollRouterIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.now = 50.0
        self.target = TargetLease("owned-scroll-surface", os.getpid(), 7001)
        self.surface = AppOwnedScrollSurface(self.target, initial_position=50)
        self.router = CommandRouter(
            self.target,
            adapter=object(),
            scroll_surface=self.surface,
            dry_run=False,
            clock=lambda: self.now,
        )
        self.scroll_sink = ScrollIntentCommandSink(self.router, self.target, step=2)
        self.sink = RecordingScrollSink(self.scroll_sink)
        self.interpreter = GestureInterpreter(self.sink, clock=lambda: self.now)

    def make_pipeline(self, poses):
        frames = [
            FrameReadResult(FrameReadKind.FRAME, CapturedFrame(timestamp, pose))
            for timestamp, pose, _wrist_y in poses
        ]
        provider = ScriptedProvider([
            [landmarks(pose, wrist_y)] for _timestamp, pose, wrist_y in poses
        ])
        source = ScriptedSource(frames)
        pipeline = GestureFramePipeline(
            source_factory=lambda: source,
            landmark_provider_factory=lambda: provider,
            interpreter=self.interpreter,
            diagnostic_sink=DiagnosticIntentSink(),
        )
        return pipeline, source, provider

    def feed(self, pipeline, timestamp):
        self.now = timestamp
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)

    def test_synthetic_scroll_changes_surface_then_stop_drains_and_rejects_late_scroll(self):
        pipeline, source, provider = self.make_pipeline([
            (50.00, "open", 0.75),
            (50.05, "scroll", 0.75),
            (50.10, "scroll", 0.61),
            (50.15, "open", 0.75),
            (50.20, "scroll", 0.75),
            (50.25, "scroll", 0.61),
        ])
        before = self.surface.read_position(self.target)
        pipeline.resume()
        for timestamp in (50.00, 50.05, 50.10):
            self.feed(pipeline, timestamp)

        self.assertEqual([r.status for r in self.sink.results], [CommandStatus.QUEUED])
        executed = self.router.process_pending()
        after_scroll = self.surface.read_position(self.target)
        self.assertEqual(executed[0].status, CommandStatus.SUCCEEDED)
        self.assertEqual(before, 50)
        self.assertEqual(after_scroll, 48)
        self.assertEqual(executed[0].observed_state, str(after_scroll))
        self.assertNotEqual(after_scroll, before)

        for timestamp in (50.15, 50.20, 50.25):
            self.feed(pipeline, timestamp)
        self.assertEqual(self.sink.results[-1].status, CommandStatus.QUEUED)
        self.assertEqual(len(self.sink.results), 2)

        # Close the command gate before pausing/releasing the frame source.
        self.router.emergency_disable()
        self.assertTrue(pipeline.pause())
        self.sink.emit(GestureIntent(
            GestureIntentKind.SCROLL, 50.30, direction=ScrollDirection.DOWN
        ))

        self.assertEqual(self.sink.results[-1].status, CommandStatus.DISABLED)
        self.assertEqual(self.router.process_pending(), [])
        self.assertEqual(self.surface.read_position(self.target), after_scroll)
        self.assertTrue(source.closed)
        self.assertTrue(provider.closed)

    def test_foreign_target_and_unavailable_scroll_surface_fail_closed(self):
        foreign = self.router.submit(Command(
            command_id="foreign-scroll",
            action="scroll_by",
            target_id="another-target",
            issued_at=self.now,
            scroll_delta=2,
        ))
        self.assertEqual(foreign.status, CommandStatus.QUEUED)
        self.assertEqual(self.router.process_pending()[0].status, CommandStatus.REJECTED)
        self.assertEqual(self.surface.read_position(self.target), 50)

        without_surface = CommandRouter(
            self.target, adapter=object(), dry_run=False, clock=lambda: self.now
        )
        without_surface.submit(Command(
            command_id="missing-surface-scroll",
            action="scroll_by",
            target_id=self.target.target_id,
            issued_at=self.now,
            scroll_delta=2,
        ))
        result = without_surface.process_pending()[0]
        self.assertEqual(result.status, CommandStatus.FAILED)
        self.assertEqual(self.surface.read_position(self.target), 50)

    def test_sink_ignores_non_scroll_and_directionless_intents(self):
        self.assertIsNone(self.scroll_sink.emit(GestureIntent(
            GestureIntentKind.MOVE_CURSOR, self.now, x=0.4, y=0.6
        )))
        self.assertIsNone(self.scroll_sink.emit(GestureIntent(
            GestureIntentKind.SCROLL, self.now, direction=None
        )))
        self.assertEqual(self.router.process_pending(), [])
        self.assertEqual(self.surface.read_position(self.target), 50)
        self.assertEqual(self.sink.results, [])

    def test_scroll_command_rejects_invalid_or_caption_coupled_delta(self):
        invalid = (0, -11, 11, True, False, 1.5)
        for delta in invalid:
            with self.subTest(delta=delta):
                with self.assertRaises(ValueError):
                    Command(
                        command_id="invalid-scroll",
                        action="scroll_by",
                        target_id=self.target.target_id,
                        issued_at=self.now,
                        scroll_delta=delta,
                    )
        with self.assertRaises(ValueError):
            Command(
                command_id="caption-coupled-scroll",
                action="scroll_by",
                target_id=self.target.target_id,
                issued_at=self.now,
                caption="not a scroll value",
                scroll_delta=2,
            )

    def test_internal_page_navigation_and_zoom_have_separate_bounded_payloads(self):
        self.router.submit(Command(
            command_id="page-next", action="navigate_by", target_id=self.target.target_id,
            issued_at=self.now, navigation_delta=1,
        ))
        page_result = self.router.process_pending()[0]
        self.assertEqual(page_result.status, CommandStatus.SUCCEEDED)
        self.assertEqual(page_result.observed_state, "60")

        self.router.submit(Command(
            command_id="zoom-in", action="zoom_by", target_id=self.target.target_id,
            issued_at=self.now, zoom_delta=10,
        ))
        zoom_result = self.router.process_pending()[0]
        self.assertEqual(zoom_result.status, CommandStatus.SUCCEEDED)
        self.assertEqual(zoom_result.observed_state, "110")

        for action, kwargs in (
            ("navigate_by", {"navigation_delta": 0}),
            ("navigate_by", {"navigation_delta": 2}),
            ("zoom_by", {"zoom_delta": 0}),
            ("zoom_by", {"zoom_delta": 11}),
            ("zoom_by", {"zoom_delta": True}),
        ):
            with self.subTest(action=action, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Command(
                        command_id="invalid-internal-action", action=action,
                        target_id=self.target.target_id, issued_at=self.now, **kwargs,
                    )


if __name__ == "__main__":
    unittest.main()
