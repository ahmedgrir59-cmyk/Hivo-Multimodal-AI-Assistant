import os
import unittest

from multimodal_assistant.application_controller import ApplicationController
from multimodal_assistant.audio_input import VoskUtteranceDecoder
from multimodal_assistant.contracts import CommandStatus, TargetLease
from multimodal_assistant.gesture_pipeline import CapturedFrame, DiagnosticIntentSink, FrameReadKind, FrameReadResult, GestureFramePipeline, PipelineStepStatus
from multimodal_assistant.gestures import GestureIntent, GestureIntentKind, GestureInterpreter, Landmark, ScrollDirection
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.scroll_surface import AppOwnedScrollSurface


class NoOpCaptionAdapter:
    def set_test_window_caption(self, _target, _caption):
        return False


class IdleSource:
    def __init__(self):
        self.closed = False

    def read(self, _timeout):
        return FrameReadResult(FrameReadKind.TIMEOUT)

    def close(self):
        self.closed = True


class NoHands:
    def close(self):
        pass

    def detect(self, _frame, _timestamp):
        return []


def landmarks(pose, wrist_y=0.75):
    points = [Landmark(0.5, 0.5) for _ in range(21)]
    points[0] = Landmark(0.5, wrist_y)
    extended = {"open": {8, 12, 16, 20}, "scroll": {8, 12}}[pose]
    for pip, tip, x in ((6, 8, 0.45), (10, 12, 0.53), (14, 16, 0.61), (18, 20, 0.69)):
        points[pip] = Landmark(x, wrist_y - 0.20)
        points[tip] = Landmark(x, wrist_y - (0.44 if tip in extended else 0.05))
    points[4] = Landmark(0.93, wrist_y - 0.12)
    return tuple(points)


class ScriptedSource:
    def __init__(self, frames, clock):
        self.frames = list(frames)
        self.clock = clock
        self.closed = False

    def read(self, _timeout):
        stamp, pose, wrist = self.frames.pop(0)
        self.clock["now"] = stamp
        return FrameReadResult(FrameReadKind.FRAME, CapturedFrame(stamp, (pose, wrist)))

    def close(self):
        self.closed = True


class ScriptedLandmarks:
    def __init__(self, frames):
        self.frames = list(frames)

    def detect(self, _frame, _stamp):
        pose, wrist = _frame
        return [landmarks(pose, wrist)]

    def close(self):
        pass


class IntentBridge:
    def __init__(self, app):
        self.app = app

    def emit(self, intent):
        self.app.submit_gesture(intent)


class FakeRecognizer:
    def __init__(self, text):
        self.text = text

    def AcceptWaveform(self, _pcm):
        return False

    def FinalResult(self):
        import json
        return json.dumps({"text": self.text})


class ApplicationControllerTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.target = TargetLease("app-test", os.getpid(), 1)
        self.surface = AppOwnedScrollSurface(self.target, initial_position=50)
        self.router = CommandRouter(
            self.target, NoOpCaptionAdapter(), scroll_surface=self.surface,
            dry_run=False, clock=lambda: self.now,
        )
        self.source = IdleSource()
        self.pipeline = GestureFramePipeline(
            source_factory=lambda: self.source,
            landmark_provider_factory=NoHands,
            interpreter=GestureInterpreter(DiagnosticIntentSink(), clock=lambda: self.now),
            diagnostic_sink=DiagnosticIntentSink(),
        )
        self.app = ApplicationController(
            self.target, self.router, self.surface, self.pipeline,
            clock=lambda: self.now, fusion_window_seconds=0.25,
        )

    def test_typed_allowlisted_scroll_changes_surface_after_fusion_window(self):
        before = self.surface.read_position(self.target)
        result = self.app.submit_text("انزل تحت", source="typed")
        self.assertEqual(result.kind, "staged")
        self.assertEqual(self.surface.read_position(self.target), before)
        self.now += 0.26
        executed = self.app.tick()
        self.assertEqual([x.status for x in executed], [CommandStatus.SUCCEEDED])
        self.assertNotEqual(self.surface.read_position(self.target), before)

    def test_gesture_and_text_same_action_in_window_are_deduplicated(self):
        self.app.submit_gesture(GestureIntent(
            GestureIntentKind.SCROLL, self.now, direction=ScrollDirection.DOWN
        ))
        text = self.app.submit_text("انزل تحت", source="audio")
        self.assertEqual(text.kind, "duplicate")
        self.now += 0.26
        self.app.tick()
        self.assertEqual(self.surface.read_position(self.target), 52)

    def test_conflicting_cross_source_actions_are_held_for_clarification(self):
        self.app.submit_text("انزل تحت", source="typed")
        result = self.app.submit_text("اطلع فوق", source="audio")
        self.assertEqual(result.kind, "clarification_required")
        self.now += 0.26
        self.app.tick()
        self.assertEqual(self.surface.read_position(self.target), 50)

    def test_audio_can_choose_second_conflicting_action(self):
        self.app.submit_text("انزل تحت", source="typed")
        self.app.submit_text("اطلع فوق", source="audio")
        self.assertEqual(self.app.submit_text("التاني", source="audio").kind, "staged")
        self.now += .26
        self.assertEqual(self.app.tick()[0].status, CommandStatus.SUCCEEDED)
        self.assertEqual(self.surface.read_position(self.target), 48)

    def test_dialogue_cancel_and_expiry_prevent_action(self):
        self.app.submit_text("انزل تحت", source="typed")
        self.app.submit_text("اطلع فوق", source="audio")
        self.assertEqual(self.app.submit_text("إلغاء", source="audio").kind, "cancelled")
        self.assertIsNone(self.app.clarification_options)
        self.app.submit_text("انزل تحت", source="typed")
        self.app.submit_text("اطلع فوق", source="audio")
        self.now += 16
        self.assertEqual(self.app.submit_text("الأول", source="audio").kind, "rejected")
        self.assertEqual(self.app.tick(), [])
        self.assertEqual(self.surface.read_position(self.target), 50)

    def test_stale_voice_choice_cannot_execute(self):
        self.app.submit_text("انزل تحت", source="typed")
        self.app.submit_text("اطلع فوق", source="audio")
        self.assertEqual(self.app.submit_text("الأول", source="audio",
                                             timestamp=self.now-3).kind, "rejected")
        self.assertIsNotNone(self.app.clarification_options)

    def test_invalid_or_untrusted_text_never_reaches_router(self):
        before = self.surface.read_position(self.target)
        result = self.app.submit_text("من فضلك انزل تحت", source="wav")
        self.assertEqual(result.kind, "rejected")
        self.now += 1
        self.assertEqual(self.app.tick(), [])
        self.assertEqual(self.surface.read_position(self.target), before)

    def test_emergency_stop_clears_fusion_and_router_before_pausing_pipeline(self):
        self.pipeline.resume()
        self.app.submit_text("انزل تحت", source="typed")
        result = self.app.stop()
        self.assertEqual(result.kind, "stopped")
        self.assertTrue(self.source.closed)
        late = self.app.submit_text("اطلع فوق", source="audio")
        self.assertEqual(late.kind, "stopped")
        self.now += 1
        self.assertEqual(self.app.tick(), [])
        self.assertEqual(self.surface.read_position(self.target), 50)

    def test_source_cleanup_failure_is_reported_after_stop_latches_router(self):
        app = ApplicationController(
            self.target, self.router, self.surface, self.pipeline,
            clock=lambda: self.now, source_stoppers=(lambda: False,),
        )
        result = app.stop()
        self.assertEqual(result.message, "stop-latched-resource-cleanup-failed")
        late = app.submit_gesture(GestureIntent(
            GestureIntentKind.SCROLL, self.now, direction=ScrollDirection.DOWN
        ))
        self.assertEqual(late.kind, "stopped")
        self.assertEqual(self.surface.read_position(self.target), 50)

    def test_real_gesture_pipeline_crosses_app_fusion_and_router_into_surface(self):
        clock = {"now": 10.0}
        frames = [(10.00, "open", 0.75), (10.05, "scroll", 0.75), (10.10, "scroll", 0.61)]
        source = ScriptedSource(frames, clock)
        provider = ScriptedLandmarks(frames)
        app = ApplicationController(
            self.target, self.router, self.surface, self.pipeline,
            clock=lambda: clock["now"], fusion_window_seconds=0.25,
        )
        pipeline = GestureFramePipeline(
            source_factory=lambda: source,
            landmark_provider_factory=lambda: provider,
            interpreter=GestureInterpreter(IntentBridge(app), clock=lambda: clock["now"]),
            diagnostic_sink=DiagnosticIntentSink(),
        )
        before = self.surface.read_position(self.target)
        pipeline.resume()
        for _ in frames:
            self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)
        self.now = 10.4
        clock["now"] = 10.4
        executed = app.tick()
        after = self.surface.read_position(self.target)
        self.assertEqual([item.status for item in executed], [CommandStatus.SUCCEEDED])
        self.assertEqual((before, after), (50, 48))
        self.assertEqual(executed[0].observed_state, "48")
        self.assertTrue(pipeline.close())

    def test_vosk_full_transcript_uses_same_fusion_and_changes_surface(self):
        decoder = VoskUtteranceDecoder(
            FakeRecognizer("انزل تحت"), self.app, sample_rate_hz=16000,
            clock=lambda: self.now,
        )
        decoder.feed(b"\x00\x00" * 64, sample_rate_hz=16000, captured_at=9.99)
        outcome = decoder.finish()
        self.assertEqual(outcome.transcript, "انزل تحت")
        self.assertEqual(outcome.dispatch_result.kind, "staged")
        self.now += 0.26
        results = self.app.tick()
        self.assertEqual([result.status for result in results], [CommandStatus.SUCCEEDED])
        self.assertEqual(self.surface.read_position(self.target), 52)

    def test_simultaneous_opposite_gesture_and_audio_are_held_for_clarification(self):
        clock = {"now": 10.0}
        frames = [(10.00, "open", 0.75), (10.05, "scroll", 0.75), (10.10, "scroll", 0.61)]
        source = ScriptedSource(frames, clock)
        provider = ScriptedLandmarks(frames)
        app = ApplicationController(
            self.target, self.router, self.surface, self.pipeline,
            clock=lambda: clock["now"], fusion_window_seconds=0.25,
        )
        pipeline = GestureFramePipeline(
            source_factory=lambda: source,
            landmark_provider_factory=lambda: provider,
            interpreter=GestureInterpreter(IntentBridge(app), clock=lambda: clock["now"]),
            diagnostic_sink=DiagnosticIntentSink(),
        )
        pipeline.resume()
        for _ in frames:
            pipeline.process_next()
        conflict = app.submit_text("انزل تحت", source="audio", timestamp=10.10)
        self.assertEqual(conflict.kind, "clarification_required")
        clock["now"] = 10.4
        self.now = 10.4
        self.assertEqual(app.tick(), [])
        self.assertEqual(self.surface.read_position(self.target), 50)
        self.assertTrue(pipeline.close())

    def test_voice_navigation_and_zoom_change_internal_surface_state(self):
        page = self.app.submit_text("الصفحة التالية", source="typed")
        self.assertEqual(page.kind, "staged")
        self.now += 0.26
        self.assertEqual(self.app.tick()[0].observed_state, "60")

        zoom = self.app.submit_text("كبر", source="audio")
        self.assertEqual(zoom.kind, "staged")
        self.now += 0.26
        self.assertEqual(self.app.tick()[0].observed_state, "110")
        self.assertEqual(self.surface.read_zoom(self.target), 110)

    def test_gesture_mode_maps_vertical_scroll_frame_to_zoom_and_navigation(self):
        self.assertTrue(self.app.set_gesture_mode("zoom"))
        result = self.app.submit_gesture(GestureIntent(
            GestureIntentKind.SCROLL, self.now, direction=ScrollDirection.UP
        ))
        self.assertEqual(result.kind, "staged")
        self.now += 0.26
        self.assertEqual(self.app.tick()[0].observed_state, "110")

        self.assertTrue(self.app.set_gesture_mode("navigation"))
        result = self.app.submit_gesture(GestureIntent(
            GestureIntentKind.SCROLL, self.now, direction=ScrollDirection.DOWN
        ))
        self.assertEqual(result.kind, "staged")
        self.now += 0.26
        self.assertEqual(self.app.tick()[0].observed_state, "60")

    def test_hybrid_audio_action_requires_fresh_app_owned_gesture_target(self):
        app = ApplicationController(
            self.target, self.router, self.surface, self.pipeline,
            clock=lambda: self.now, target_selector=lambda x, y: (
                self.target.target_id if 0.25 <= x <= 0.75 and 0.25 <= y <= 0.75 else None
            ),
        )
        app.set_hybrid_targeting(True)
        before = self.surface.read_position(self.target)
        missing = app.submit_text("الصفحة التالية", source="audio")
        self.assertEqual(missing.kind, "rejected")
        self.assertEqual(self.surface.read_position(self.target), before)

        selected = app.submit_gesture(GestureIntent(
            GestureIntentKind.MOVE_CURSOR, self.now, x=0.5, y=0.5
        ))
        self.assertEqual(selected.kind, "target_selected")
        action = app.submit_text("الصفحة التالية", source="audio")
        self.assertEqual(action.kind, "staged")
        self.now += 0.26
        result = app.tick()
        self.assertEqual(result[0].status, CommandStatus.SUCCEEDED)
        self.assertEqual(self.surface.read_position(self.target), before + 10)

    def test_hybrid_rejects_off_target_foreign_and_expired_selection(self):
        app = ApplicationController(
            self.target, self.router, self.surface, self.pipeline,
            clock=lambda: self.now, target_selector=lambda x, y: (
                "foreign-target" if x > 0.8 else
                self.target.target_id if 0.25 <= x <= 0.75 and 0.25 <= y <= 0.75 else None
            ),
        )
        app.set_hybrid_targeting(True)
        off_target = app.submit_gesture(GestureIntent(
            GestureIntentKind.MOVE_CURSOR, self.now, x=0.1, y=0.1
        ))
        self.assertEqual(off_target.kind, "target_rejected")
        foreign = app.submit_gesture(GestureIntent(
            GestureIntentKind.MOVE_CURSOR, self.now, x=0.9, y=0.5
        ))
        self.assertEqual(foreign.kind, "target_rejected")
        self.assertEqual(app.submit_text("كبر", source="audio").kind, "rejected")

        app.submit_gesture(GestureIntent(
            GestureIntentKind.MOVE_CURSOR, self.now, x=0.5, y=0.5
        ))
        self.now += 2.01
        expired = app.submit_text("كبر", source="audio")
        self.assertEqual(expired.kind, "rejected")
        self.assertEqual(self.surface.read_zoom(self.target), 100)

    def test_hybrid_command_is_cancelled_if_target_is_lost_before_router_tick(self):
        app = ApplicationController(
            self.target, self.router, self.surface, self.pipeline,
            clock=lambda: self.now, target_selector=lambda x, y: (
                self.target.target_id if 0.25 <= x <= 0.75 and 0.25 <= y <= 0.75 else None
            ),
        )
        app.set_hybrid_targeting(True)
        app.submit_gesture(GestureIntent(
            GestureIntentKind.MOVE_CURSOR, self.now, x=0.5, y=0.5
        ))
        self.assertEqual(app.submit_text("كبر", source="audio").kind, "staged")
        app.submit_gesture(GestureIntent(
            GestureIntentKind.MOVE_CURSOR, self.now + 0.05, x=0.05, y=0.05
        ))
        self.now += 0.30
        results = app.tick()
        self.assertEqual([result.status for result in results], [CommandStatus.REJECTED])
        self.assertEqual(self.surface.read_zoom(self.target), 100)

    def test_hybrid_selection_is_cleared_by_stop_and_does_not_rearm(self):
        app = ApplicationController(
            self.target, self.router, self.surface, self.pipeline,
            clock=lambda: self.now, target_selector=lambda x, y: self.target.target_id,
        )
        app.set_hybrid_targeting(True)
        app.submit_gesture(GestureIntent(
            GestureIntentKind.MOVE_CURSOR, self.now, x=0.5, y=0.5
        ))
        stopped = app.stop()
        self.assertEqual(stopped.kind, "stopped")
        self.assertIsNone(app.selected_target_id)
        late = app.submit_gesture(GestureIntent(
            GestureIntentKind.MOVE_CURSOR, self.now, x=0.5, y=0.5
        ))
        self.assertEqual(late.kind, "stopped")
        self.assertEqual(app.submit_text("كبر", source="audio").kind, "stopped")

    def test_clarification_options_require_explicit_choice_then_execute(self):
        self.app.submit_text("الصفحة التالية", source="typed")
        conflict = self.app.submit_text("الصفحة السابقة", source="audio")
        self.assertEqual(conflict.kind, "clarification_required")
        options = self.app.clarification_options
        self.assertEqual(len(options), 2)
        self.assertEqual(self.surface.read_position(self.target), 50)

        chosen = self.app.resolve_clarification(0)
        self.assertEqual(chosen.kind, "staged")
        self.now += 0.26
        result = self.app.tick()[0]
        self.assertEqual(result.status, CommandStatus.SUCCEEDED)
        self.assertEqual(self.surface.read_position(self.target), 60)
        self.assertIsNone(self.app.clarification_options)


if __name__ == "__main__":
    unittest.main()
