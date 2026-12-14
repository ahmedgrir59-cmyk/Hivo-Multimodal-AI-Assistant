import unittest

from multimodal_assistant.gesture_pipeline import (
    CapturedFrame,
    DiagnosticIntentSink,
    FrameReadKind,
    FrameReadResult,
    GestureFramePipeline,
    PipelineStepStatus,
)
from multimodal_assistant.gestures import (
    GestureIntentKind,
    GestureInterpreter,
    Landmark,
    LandmarkSample,
)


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


class ScriptedSource:
    def __init__(self, results, *, close_fails=False):
        self.results = list(results)
        self.timeouts = []
        self.close_count = 0
        self.close_fails = close_fails

    def read(self, timeout_seconds):
        self.timeouts.append(timeout_seconds)
        value = self.results.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    def close(self):
        self.close_count += 1
        if self.close_fails:
            raise RuntimeError("close failed")


class ScriptedProvider:
    def __init__(self, detections):
        self.detections = list(detections)
        self.frames = []
        self.timestamps = []
        self.close_count = 0

    def detect(self, frame, captured_at):
        self.frames.append(frame)
        self.timestamps.append(captured_at)
        value = self.detections.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    def close(self):
        self.close_count += 1


class GestureFramePipelineTests(unittest.TestCase):
    def setUp(self):
        self.now = 20.0
        self.sink = DiagnosticIntentSink()
        self.interpreter = GestureInterpreter(self.sink, clock=lambda: self.now)
        self.sources = []
        self.providers = []

    def make_pipeline(self, source_scripts, provider_scripts, *, read_timeout_seconds=0.05):
        source_index = iter(source_scripts)
        provider_index = iter(provider_scripts)

        def source_factory():
            source = next(source_index)
            self.sources.append(source)
            return source

        def provider_factory():
            provider = next(provider_index)
            self.providers.append(provider)
            return provider

        return GestureFramePipeline(
            source_factory=source_factory,
            landmark_provider_factory=provider_factory,
            interpreter=self.interpreter,
            diagnostic_sink=self.sink,
            read_timeout_seconds=read_timeout_seconds,
        )

    @staticmethod
    def frame_result(timestamp, value):
        return FrameReadResult(FrameReadKind.FRAME, CapturedFrame(timestamp, value))

    def test_same_entry_path_uses_capture_monotonic_time_and_emits_diagnostic_intent(self):
        source = ScriptedSource([
            self.frame_result(20.00, "neutral-frame"),
            self.frame_result(20.05, "pinch-frame"),
        ])
        provider = ScriptedProvider([[hand("open")], [hand("pinch", pinch_distance=0.02)]])
        pipeline = self.make_pipeline([source], [provider])
        pipeline.resume()

        self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)
        self.now = 20.05
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)

        self.assertEqual([item.kind for item in self.sink.intents], [GestureIntentKind.LEFT_CLICK])
        self.assertEqual(self.sink.intents[0].timestamp, 20.05)
        self.assertEqual(provider.frames, ["neutral-frame", "pinch-frame"])
        self.assertEqual(provider.timestamps, [20.00, 20.05])
        self.assertEqual(source.timeouts, [0.05, 0.05])

    def test_no_hand_invalid_landmarks_and_multiple_hands_each_fail_closed(self):
        invalid = hand("pinch", pinch_distance=0.02)[:-1]
        source = ScriptedSource([
            self.frame_result(20.00, "neutral"),
            self.frame_result(20.05, "no-hand"),
            self.frame_result(20.10, "pinched-no-hand"),
            self.frame_result(20.15, "neutral-again"),
            self.frame_result(20.20, "multiple"),
            self.frame_result(20.25, "pinched-after-multiple"),
            self.frame_result(20.30, "invalid"),
            self.frame_result(20.35, "pinched-after-invalid"),
        ])
        provider = ScriptedProvider([
            [hand("open")], [], [hand("pinch", pinch_distance=0.02)],
            [hand("open")], [hand("open"), hand("open")],
            [hand("pinch", pinch_distance=0.02)], [invalid],
            [hand("pinch", pinch_distance=0.02)],
        ])
        pipeline = self.make_pipeline([source], [provider])
        pipeline.resume()

        observed = []
        for t in (20.00, 20.05, 20.10, 20.15, 20.20, 20.25, 20.30, 20.35):
            self.now = t
            observed.append(pipeline.process_next())

        self.assertEqual(
            observed,
            [PipelineStepStatus.FRAME_PROCESSED, PipelineStepStatus.NO_HAND,
             PipelineStepStatus.FRAME_PROCESSED, PipelineStepStatus.FRAME_PROCESSED,
             PipelineStepStatus.MULTIPLE_HANDS, PipelineStepStatus.FRAME_PROCESSED,
             PipelineStepStatus.INVALID_LANDMARKS, PipelineStepStatus.FRAME_PROCESSED],
        )
        self.assertEqual(self.sink.intents, [])

    def test_non_numeric_landmark_is_invalid_and_cannot_retain_armed_state(self):
        invalid = list(hand("pinch", pinch_distance=0.02))
        invalid[7] = Landmark("bad-coordinate", 0.2)
        source = ScriptedSource([
            self.frame_result(20.00, "neutral"),
            self.frame_result(20.05, "invalid-coordinate"),
            self.frame_result(20.10, "pinch-after-invalid"),
        ])
        provider = ScriptedProvider([[hand("open")], [tuple(invalid)],
                                     [hand("pinch", pinch_distance=0.02)]])
        pipeline = self.make_pipeline([source], [provider])
        pipeline.resume()

        self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.INVALID_LANDMARKS)
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)
        self.assertEqual(self.sink.intents, [])
        pipeline.close()

    def test_timeout_resets_interpreter_without_claiming_to_interrupt_read(self):
        source = ScriptedSource([
            self.frame_result(20.00, "neutral"),
            FrameReadResult(FrameReadKind.TIMEOUT),
            self.frame_result(20.05, "pinch-after-timeout"),
            self.frame_result(20.10, "neutral-again"),
            self.frame_result(20.15, "pinch-rearmed"),
        ])
        provider = ScriptedProvider([
            [hand("open")], [hand("pinch", pinch_distance=0.02)],
            [hand("open")], [hand("pinch", pinch_distance=0.02)],
        ])
        pipeline = self.make_pipeline([source], [provider], read_timeout_seconds=0.2)
        pipeline.resume()
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.TIMEOUT)
        self.now = 20.05
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)
        self.assertEqual(self.sink.intents, [])
        self.assertEqual(source.close_count, 0)

        self.now = 20.10
        pipeline.process_next()
        self.now = 20.15
        pipeline.process_next()
        self.assertEqual([item.kind for item in self.sink.intents], [GestureIntentKind.LEFT_CLICK])
        self.assertEqual(source.timeouts, [0.2] * 5)
        pipeline.pause()

    def test_eof_closes_resources_clears_pending_intents_and_requires_explicit_resume(self):
        source = ScriptedSource([
            self.frame_result(20.00, "neutral"),
            self.frame_result(20.05, "pinch"),
            FrameReadResult(FrameReadKind.END_OF_STREAM),
        ])
        provider = ScriptedProvider([[hand("open")], [hand("pinch", pinch_distance=0.02)]])
        resumed_source = ScriptedSource([self.frame_result(21.00, "pinch-after-resume")])
        resumed_provider = ScriptedProvider([[hand("pinch", pinch_distance=0.02)]])
        pipeline = self.make_pipeline([source, resumed_source], [provider, resumed_provider])
        pipeline.resume()
        pipeline.process_next()
        self.now = 20.05
        pipeline.process_next()
        self.assertEqual(len(self.sink.intents), 1)
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.END_OF_STREAM)

        self.assertEqual(self.sink.intents, [])
        self.assertEqual((source.close_count, provider.close_count), (1, 1))
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.PAUSED)
        pipeline.resume()
        self.now = 21.00
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.FRAME_PROCESSED)
        self.assertEqual(self.sink.intents, [])
        pipeline.close()

    def test_pause_clears_pending_output_before_explicit_resume(self):
        source = ScriptedSource([
            self.frame_result(20.00, "neutral"),
            self.frame_result(20.05, "pinch"),
        ])
        provider = ScriptedProvider([[hand("open")], [hand("pinch", pinch_distance=0.02)]])
        resumed_source = ScriptedSource([
            self.frame_result(21.00, "pinch-on-resume"),
            self.frame_result(21.05, "neutral-after-resume"),
            self.frame_result(21.10, "new-pinch"),
        ])
        resumed_provider = ScriptedProvider([
            [hand("pinch", pinch_distance=0.02)], [hand("open")],
            [hand("pinch", pinch_distance=0.02)],
        ])
        pipeline = self.make_pipeline([source, resumed_source], [provider, resumed_provider])
        pipeline.resume()
        pipeline.process_next()
        self.now = 20.05
        pipeline.process_next()
        self.assertEqual(len(self.sink.intents), 1)

        self.assertTrue(pipeline.pause())
        self.assertEqual(self.sink.intents, [])
        self.assertEqual((source.close_count, provider.close_count), (1, 1))
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.PAUSED)
        pipeline.resume()
        for t in (21.00, 21.05, 21.10):
            self.now = t
            pipeline.process_next()
        self.assertEqual([item.kind for item in self.sink.intents], [GestureIntentKind.LEFT_CLICK])
        pipeline.close()

    def test_source_and_inference_errors_close_both_owned_resources(self):
        source = ScriptedSource([
            self.frame_result(20.00, "neutral"),
            self.frame_result(20.05, "pinch"),
            RuntimeError("read failed"),
        ])
        provider = ScriptedProvider([[hand("open")], [hand("pinch", pinch_distance=0.02)]])
        pipeline = self.make_pipeline([source], [provider])
        pipeline.resume()
        pipeline.process_next()
        self.now = 20.05
        pipeline.process_next()
        self.assertEqual(len(self.sink.intents), 1)
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.SOURCE_ERROR)
        self.assertEqual(self.sink.intents, [])
        self.assertEqual((source.close_count, provider.close_count), (1, 1))

        source2 = ScriptedSource([self.frame_result(20.00, "frame")])
        provider2 = ScriptedProvider([RuntimeError("inference failed")])
        pipeline2 = self.make_pipeline([source2], [provider2])
        pipeline2.resume()
        self.assertEqual(pipeline2.process_next(), PipelineStepStatus.INFERENCE_ERROR)
        self.assertEqual((source2.close_count, provider2.close_count), (1, 1))

    def test_pause_and_context_exit_clear_output_and_close_resources(self):
        source = ScriptedSource([self.frame_result(20.00, "neutral"), self.frame_result(20.05, "pinch")])
        provider = ScriptedProvider([[hand("open")], [hand("pinch", pinch_distance=0.02)]])
        pipeline = self.make_pipeline([source], [provider])
        with pipeline:
            pipeline.resume()
            pipeline.process_next()
            self.now = 20.05
            pipeline.process_next()
            self.assertEqual(len(self.sink.intents), 1)

        self.assertEqual(self.sink.intents, [])
        self.assertEqual((source.close_count, provider.close_count), (1, 1))

        with self.assertRaises(RuntimeError):
            pipeline.resume()

    def test_close_failure_latches_session_and_prevents_resume(self):
        source = ScriptedSource([], close_fails=True)
        provider = ScriptedProvider([])
        unused_source = ScriptedSource([])
        unused_provider = ScriptedProvider([])
        pipeline = self.make_pipeline([source, unused_source], [provider, unused_provider])
        pipeline.resume()

        self.assertFalse(pipeline.pause())
        self.assertEqual((source.close_count, provider.close_count), (1, 1))
        self.assertEqual(pipeline.process_next(), PipelineStepStatus.PAUSED)
        with self.assertRaises(RuntimeError):
            pipeline.resume()
        self.assertEqual((len(self.sources), len(self.providers)), (1, 1))


if __name__ == "__main__":
    unittest.main()
