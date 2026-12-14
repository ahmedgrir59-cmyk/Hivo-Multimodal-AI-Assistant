"""Injected end-to-end safety checks; no native input or devices are used."""

import os
import threading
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
from multimodal_assistant.gestures import (
    GestureIntent,
    GestureInterpreter,
    GestureIntentKind,
    Landmark,
)
from multimodal_assistant.router import CommandRouter


def hand(pose, *, pinch_distance=0.12):
    points = [Landmark(0.5, 0.5) for _ in range(21)]
    extended = {"open": {8, 12, 16, 20}, "pinch": set()}[pose]
    for pip, tip, x in ((6, 8, 0.45), (10, 12, 0.53), (14, 16, 0.61), (18, 20, 0.69)):
        points[pip] = Landmark(x, 0.30)
        points[tip] = Landmark(x, 0.10 if tip in extended else 0.25)
    if pose == "pinch":
        points[4] = Landmark(points[8].x + pinch_distance, points[8].y)
    else:
        points[4] = Landmark(0.93, 0.38)
    return tuple(points)


class RecordingActionAdapter:
    def __init__(self):
        self.invocations = []

    def set_test_window_caption(self, target, caption):
        self.invocations.append((target.target_id, caption))
        return True


class ScriptedSource:
    def __init__(self, results):
        self.results = list(results)
        self.closed = False
        self.close_count = 0
        self.read_entered = threading.Event()

    def read(self, _timeout_seconds):
        self.read_entered.set()
        value = self.results.pop(0)
        if isinstance(value, threading.Event):
            value.wait()
            return FrameReadResult(FrameReadKind.FRAME, CapturedFrame(10.05, "late-pinch"))
        return value

    def close(self):
        self.closed = True
        self.close_count += 1


class ScriptedProvider:
    def __init__(self, detections):
        self.detections = list(detections)
        self.closed = False
        self.close_count = 0
        self.detect_count = 0

    def detect(self, _frame, _captured_at):
        self.detect_count += 1
        return self.detections.pop(0)

    def close(self):
        self.closed = True
        self.close_count += 1


class RouterIntentBridge:
    """Test-only adapter for the missing app-level producer-to-router connector."""

    def __init__(self, router, target, clock):
        self.router = router
        self.target = target
        self.clock = clock
        self.sequence = 0
        self.results = []

    def emit(self, intent):
        if intent.kind != GestureIntentKind.LEFT_CLICK:
            return
        self.sequence += 1
        self.results.append(self.router.submit(Command(
            command_id=f"synthetic-{self.sequence}",
            action="set_test_window_caption",
            target_id=self.target.target_id,
            issued_at=self.clock(),
            caption="synthetic gesture intent",
        )))


class EmergencyStopIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.target = TargetLease("injected-target", os.getpid(), 1)
        self.adapter = RecordingActionAdapter()
        self.router = CommandRouter(
            self.target, self.adapter, dry_run=False, clock=lambda: self.now
        )
        self.bridge = RouterIntentBridge(self.router, self.target, lambda: self.now)
        self.interpreter = GestureInterpreter(self.bridge, clock=lambda: self.now)

    def make_pipeline(self, source, provider):
        return GestureFramePipeline(
            source_factory=lambda: source,
            landmark_provider_factory=lambda: provider,
            interpreter=self.interpreter,
            diagnostic_sink=DiagnosticIntentSink(),
        )

    def test_stop_drains_queued_synthetic_intent_and_rejects_late_producer_event(self):
        source = ScriptedSource([
            FrameReadResult(FrameReadKind.FRAME, CapturedFrame(10.00, "neutral")),
            FrameReadResult(FrameReadKind.FRAME, CapturedFrame(10.05, "pinch")),
        ])
        provider = ScriptedProvider([[hand("open")], [hand("pinch", pinch_distance=0.02)]])
        pipeline = self.make_pipeline(source, provider)
        pipeline.resume()

        self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)
        self.now = 10.05
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)
        self.assertEqual([result.status for result in self.bridge.results], [CommandStatus.QUEUED])

        self.router.emergency_disable()
        pipeline.pause()
        self.bridge.emit(GestureIntent(GestureIntentKind.LEFT_CLICK, self.now))

        self.assertEqual(self.bridge.results[-1].status, CommandStatus.DISABLED)
        self.assertEqual(self.router.process_pending(), [])
        self.assertEqual(self.adapter.invocations, [])
        self.assertTrue(source.closed)
        self.assertTrue(provider.closed)

    def test_blocked_read_cannot_be_interrupted_but_its_late_frame_emits_no_action(self):
        release_read = threading.Event()
        source = ScriptedSource([release_read])
        provider = ScriptedProvider([[hand("pinch", pinch_distance=0.02)]])
        pipeline = self.make_pipeline(source, provider)
        pipeline.resume()
        outcomes = []
        worker = threading.Thread(target=lambda: outcomes.append(pipeline.process_next()))
        worker.start()

        # Wait for the source read to begin without sleeps or device access.
        self.assertTrue(wait_until_read_blocked(source, worker))
        self.router.emergency_disable()
        pipeline.pause()
        self.assertTrue(worker.is_alive(), "pause must not claim to interrupt the blocking read")
        release_read.set()
        worker.join(timeout=2.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(outcomes, [PipelineStepStatus.PAUSED])
        self.assertEqual(self.router.process_pending(), [])
        self.assertEqual(self.adapter.invocations, [])
        self.assertEqual(provider.detect_count, 0)
        self.assertEqual(source.close_count, 1)
        self.assertEqual(provider.close_count, 1)
        self.assertTrue(source.closed)
        self.assertTrue(provider.closed)


def wait_until_read_blocked(source, worker):
    """Observe entry into the fake blocking read deterministically."""
    return source.read_entered.wait(2.0) and worker.is_alive()

