import unittest

from multimodal_assistant.gestures import (
    GestureIntentKind,
    GestureInterpreter,
    GestureThresholds,
    Landmark,
    LandmarkSample,
    ScrollDirection,
)


class RecordingIntentSink:
    def __init__(self):
        self.intents = []

    def emit(self, intent):
        self.intents.append(intent)


def hand_sample(timestamp, pose, *, wrist_y=0.75, pinch_distance=0.12, index_x=0.45):
    points = [Landmark(0.5, 0.5) for _ in range(21)]
    points[0] = Landmark(0.5, wrist_y)
    finger_points = ((6, 8, index_x), (10, 12, 0.53), (14, 16, 0.61), (18, 20, 0.69))
    extended = {
        "open": {8, 12, 16, 20},
        "move": {8},
        "scroll": {8, 12},
        "pinch": set(),
        "folded": set(),
    }[pose]
    for pip, tip, x in finger_points:
        points[pip] = Landmark(x, wrist_y - 0.20)
        points[tip] = Landmark(x, wrist_y - (0.44 if tip in extended else 0.05))
    index_tip = points[8]
    if pose == "pinch":
        points[4] = Landmark(index_tip.x + pinch_distance, index_tip.y)
    else:
        points[4] = Landmark(0.93, wrist_y - 0.12)
    return LandmarkSample(timestamp, tuple(points))


class GestureInterpreterTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.sink = RecordingIntentSink()
        self.interpreter = GestureInterpreter(self.sink, clock=lambda: self.now)

    def feed(self, sample, *, now=None):
        self.now = sample.timestamp if now is None else now
        self.interpreter.process(sample)

    def activate_neutral(self):
        self.interpreter.activate()
        self.feed(hand_sample(0.00, "open"))

    def test_inactive_by_default_and_move_pose_emits_smoothed_internal_intent(self):
        self.feed(hand_sample(0.00, "move"))
        self.assertEqual(self.sink.intents, [])

        self.activate_neutral()
        self.feed(hand_sample(0.05, "move"))

        self.assertEqual(len(self.sink.intents), 1)
        self.assertEqual(self.sink.intents[0].kind, GestureIntentKind.MOVE_CURSOR)
        self.assertAlmostEqual(self.sink.intents[0].x, 0.45)
        self.assertAlmostEqual(self.sink.intents[0].y, 0.31)
        self.feed(hand_sample(0.10, "move", index_x=0.51))
        self.assertAlmostEqual(self.sink.intents[-1].x, 0.474)

    def test_pinch_emits_one_left_click_until_release_rearms(self):
        self.activate_neutral()
        self.feed(hand_sample(0.05, "pinch", pinch_distance=0.025))
        self.feed(hand_sample(0.10, "pinch", pinch_distance=0.02))
        first_clicks = [i for i in self.sink.intents if i.kind == GestureIntentKind.LEFT_CLICK]
        self.assertEqual(len(first_clicks), 1)

        self.feed(hand_sample(0.15, "move"))
        self.feed(hand_sample(0.20, "pinch", pinch_distance=0.02))
        clicks = [i for i in self.sink.intents if i.kind == GestureIntentKind.LEFT_CLICK]
        self.assertEqual(len(clicks), 2)

    def test_two_finger_scroll_pose_emits_direction_once_without_move_or_click(self):
        self.activate_neutral()
        self.feed(hand_sample(0.05, "scroll", wrist_y=0.75))
        self.feed(hand_sample(0.10, "scroll", wrist_y=0.61))
        self.feed(hand_sample(0.15, "scroll", wrist_y=0.55))

        self.assertEqual(
            [intent.kind for intent in self.sink.intents],
            [GestureIntentKind.SCROLL],
        )
        self.assertEqual(self.sink.intents[0].direction, ScrollDirection.UP)

    def test_open_hand_idle_pose_emits_no_intents(self):
        self.activate_neutral()
        self.feed(hand_sample(0.05, "open"))

        self.assertEqual(self.sink.intents, [])

    def test_pinch_jitter_near_release_threshold_does_not_repeat_click(self):
        self.activate_neutral()
        self.feed(hand_sample(0.05, "pinch", pinch_distance=0.025))
        for timestamp, distance in ((0.10, 0.04), (0.15, 0.05), (0.20, 0.064)):
            self.feed(hand_sample(timestamp, "pinch", pinch_distance=distance))
        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            1,
        )

        self.feed(hand_sample(0.25, "pinch", pinch_distance=0.066))
        self.feed(hand_sample(0.30, "pinch", pinch_distance=0.02))
        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            2,
        )

    def test_tracking_loss_and_pinched_reacquisition_require_neutral_before_click(self):
        self.activate_neutral()
        self.feed(hand_sample(0.05, "pinch", pinch_distance=0.02))
        self.feed(LandmarkSample(0.10, None, tracking_ok=False))
        self.feed(hand_sample(0.15, "pinch", pinch_distance=0.02))
        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            1,
        )

        self.feed(hand_sample(0.20, "open"))
        self.feed(hand_sample(0.25, "pinch", pinch_distance=0.02))
        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            2,
        )

    def test_pause_suppresses_output_until_explicit_activation_and_neutral_rearm(self):
        self.activate_neutral()
        self.interpreter.pause()
        self.feed(hand_sample(0.05, "pinch", pinch_distance=0.02))
        self.interpreter.activate()
        self.feed(hand_sample(0.10, "pinch", pinch_distance=0.02))
        self.assertEqual(self.sink.intents, [])

        self.feed(hand_sample(0.15, "open"))
        self.feed(hand_sample(0.20, "pinch", pinch_distance=0.02))
        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            1,
        )

    def test_invalid_landmarks_reset_state_and_require_deliberate_neutral_rearm(self):
        self.activate_neutral()
        invalid_points = list(hand_sample(0.05, "pinch").landmarks)
        invalid_points[7] = Landmark(float("nan"), 0.2)
        self.feed(LandmarkSample(0.05, tuple(invalid_points)))
        self.feed(hand_sample(0.10, "pinch", pinch_distance=0.02))
        self.assertEqual(self.sink.intents, [])

        self.feed(hand_sample(0.15, "open"))
        self.feed(hand_sample(0.20, "pinch", pinch_distance=0.02))
        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            1,
        )

    def test_stale_and_out_of_order_frames_suppress_output_and_reset_transitions(self):
        self.activate_neutral()
        stale = hand_sample(0.05, "pinch", pinch_distance=0.02)
        self.feed(stale, now=1.0)
        self.feed(hand_sample(0.10, "pinch", pinch_distance=0.02))
        self.feed(hand_sample(0.09, "pinch", pinch_distance=0.02))
        self.assertEqual(self.sink.intents, [])

        self.feed(hand_sample(0.15, "open"))
        self.feed(hand_sample(0.20, "pinch", pinch_distance=0.02))
        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            1,
        )

    def test_future_frame_is_rejected_without_blocking_later_valid_rearm(self):
        self.activate_neutral()
        future = hand_sample(50.0, "pinch", pinch_distance=0.02)
        self.feed(future, now=0.10)
        self.feed(hand_sample(0.15, "open"))
        self.feed(hand_sample(0.20, "pinch", pinch_distance=0.02))

        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            1,
        )

    def test_scroll_down_pose_emits_one_down_intent(self):
        self.activate_neutral()
        self.feed(hand_sample(0.05, "scroll", wrist_y=0.60))
        self.feed(hand_sample(0.10, "scroll", wrist_y=0.76))

        self.assertEqual(
            [i.direction for i in self.sink.intents if i.kind == GestureIntentKind.SCROLL],
            [ScrollDirection.DOWN],
        )

    def test_out_of_range_landmark_resets_and_suppresses_gesture(self):
        self.activate_neutral()
        points = list(hand_sample(0.05, "pinch").landmarks)
        points[9] = Landmark(1.01, 0.30)
        self.feed(LandmarkSample(0.05, tuple(points)))
        self.feed(hand_sample(0.10, "pinch", pinch_distance=0.02))

        self.assertEqual(self.sink.intents, [])

    def test_silent_gap_then_pinched_frame_is_dropped_until_neutral_rearm(self):
        self.activate_neutral()
        self.feed(hand_sample(1.00, "pinch", pinch_distance=0.02))
        self.assertEqual(self.sink.intents, [])

        self.feed(hand_sample(1.05, "open"))
        self.feed(hand_sample(1.10, "pinch", pinch_distance=0.02))
        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            1,
        )

    def test_scroll_after_silent_gap_cannot_use_pre_gap_anchor(self):
        self.activate_neutral()
        self.feed(hand_sample(0.05, "scroll", wrist_y=0.75))
        self.feed(hand_sample(1.00, "scroll", wrist_y=0.50))
        self.assertEqual(self.sink.intents, [])

        self.feed(hand_sample(1.05, "open"))
        self.feed(hand_sample(1.10, "scroll", wrist_y=0.70))
        self.feed(hand_sample(1.15, "scroll", wrist_y=0.58))
        self.assertEqual(
            [i.direction for i in self.sink.intents if i.kind == GestureIntentKind.SCROLL],
            [ScrollDirection.UP],
        )

    def test_scroll_context_suppresses_transitional_pinch_until_neutral(self):
        self.activate_neutral()
        self.feed(hand_sample(0.05, "scroll", wrist_y=0.75))
        self.feed(hand_sample(0.10, "scroll", wrist_y=0.60))
        self.feed(hand_sample(0.15, "pinch", pinch_distance=0.02))
        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            0,
        )

        self.feed(hand_sample(0.20, "open"))
        self.feed(hand_sample(0.25, "pinch", pinch_distance=0.02))
        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            1,
        )

    def test_inter_frame_gap_limit_is_configurable_and_independent_of_frame_age(self):
        thresholds = GestureThresholds(
            max_frame_age_seconds=0.10,
            max_inter_frame_gap_seconds=0.80,
        )
        interpreter = GestureInterpreter(
            self.sink,
            clock=lambda: self.now,
            thresholds=thresholds,
        )
        interpreter.activate()
        self.now = 0.0
        interpreter.process(hand_sample(0.0, "open"))
        self.now = 0.5
        interpreter.process(hand_sample(0.5, "pinch", pinch_distance=0.02))

        self.assertEqual(
            sum(i.kind == GestureIntentKind.LEFT_CLICK for i in self.sink.intents),
            1,
        )

    def test_scroll_jitter_crossing_threshold_emits_only_one_tick_while_held(self):
        self.activate_neutral()
        self.feed(hand_sample(0.05, "scroll", wrist_y=0.75))
        self.feed(hand_sample(0.10, "scroll", wrist_y=0.66))
        self.assertEqual(self.sink.intents, [])
        self.feed(hand_sample(0.15, "scroll", wrist_y=0.64))
        self.feed(hand_sample(0.20, "scroll", wrist_y=0.68))
        self.feed(hand_sample(0.25, "scroll", wrist_y=0.62))

        self.assertEqual(
            [i.direction for i in self.sink.intents if i.kind == GestureIntentKind.SCROLL],
            [ScrollDirection.UP],
        )


if __name__ == "__main__":
    unittest.main()
