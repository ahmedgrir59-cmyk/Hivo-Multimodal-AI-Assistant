"""Visible no-device smoke for buttons, real Tk widget, WAV, gesture fixture and stop."""

import json
from pathlib import Path
import time
from unittest.mock import patch

from multimodal_assistant.desktop_app import AssistantDesktopApp, PROJECT_ROOT, _IntentBridge
from multimodal_assistant.gesture_pipeline import (
    CapturedFrame,
    DiagnosticIntentSink,
    FrameReadKind,
    FrameReadResult,
    GestureFramePipeline,
    PipelineStepStatus,
)
from multimodal_assistant.gestures import GestureInterpreter, Landmark
from multimodal_assistant.gestures import GestureIntent, GestureIntentKind


class _FixtureSource:
    def __init__(self, frames):
        self._frames = list(frames)
        self.closed = False

    def read(self, _timeout):
        timestamp, pose, wrist = self._frames.pop(0)
        return FrameReadResult(FrameReadKind.FRAME, CapturedFrame(timestamp, (pose, wrist)))

    def close(self):
        self.closed = True


class _FixtureLandmarks:
    def detect(self, frame, _timestamp):
        pose, wrist = frame
        points = [Landmark(0.5, 0.5) for _ in range(21)]
        points[0] = Landmark(0.5, wrist)
        extended = {
            "neutral": {8, 12, 16, 20},
            "scroll": {8, 12},
            "point": {8},
        }[pose]
        for pip, tip, x in ((6, 8, 0.45), (10, 12, 0.53), (14, 16, 0.61), (18, 20, 0.69)):
            points[pip] = Landmark(x, wrist - 0.20)
            points[tip] = Landmark(x, wrist - (0.44 if tip in extended else 0.05))
        points[4] = Landmark(0.93, wrist - 0.12)
        return [tuple(points)]

    def close(self):
        pass


def _pump_until(app, predicate, timeout=4.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.root.update()
        if predicate():
            return True
        time.sleep(0.01)
    app.root.update()
    return bool(predicate())


def _type_and_send(app, phrase):
    app.text_entry.delete(0, "end")
    app.text_entry.insert(0, phrase)
    app.send_button.invoke()


def _gesture_fixture(app, mode, wrist_end):
    app._gesture_mode_buttons[mode].invoke()
    base = time.monotonic() - 0.16
    frames = [
        (base, "neutral", 0.75),
        (base + 0.05, "scroll", 0.75),
        (base + 0.10, "scroll", wrist_end),
    ]
    source = _FixtureSource(frames)
    pipeline = GestureFramePipeline(
        source_factory=lambda: source,
        landmark_provider_factory=_FixtureLandmarks,
        interpreter=GestureInterpreter(_IntentBridge(app.controller), clock=time.monotonic),
        diagnostic_sink=DiagnosticIntentSink(),
    )
    pipeline.resume()
    for _ in frames:
        assert pipeline.process_next() == PipelineStepStatus.FRAME_PROCESSED
    return pipeline, source


def _select_target_fixture(app):
    if not app.controller.hybrid_targeting:
        app.hybrid_target_checkbutton.invoke()
    app.root.update()
    before = app.surface.read_position(app.surface.target)
    no_target = app.controller.dispatch("الصفحة التالية", timestamp=time.monotonic())
    assert no_target.kind == "rejected"
    assert app.surface.read_position(app.surface.target) == before
    outside = app.controller.submit_gesture(GestureIntent(
        kind=GestureIntentKind.MOVE_CURSOR,
        timestamp=time.monotonic(),
        x=0.01,
        y=0.01,
    ))
    assert outside.kind == "target_rejected"

    base = time.monotonic() - 0.16
    frames = [(base, "neutral", 0.95), (base + 0.05, "point", 0.99), (base + 0.10, "point", 0.99)]
    source = _FixtureSource(frames)
    pipeline = GestureFramePipeline(
        source_factory=lambda: source,
        landmark_provider_factory=_FixtureLandmarks,
        interpreter=GestureInterpreter(_IntentBridge(app.controller), clock=time.monotonic),
        diagnostic_sink=DiagnosticIntentSink(),
    )
    pipeline.resume()
    for _ in frames:
        assert pipeline.process_next() == PipelineStepStatus.FRAME_PROCESSED
    selected_target = app.controller.selected_target_id
    assert selected_target == app.surface.target.target_id
    return pipeline, source, selected_target


def main() -> int:
    app = AssistantDesktopApp()
    report = {"devices_opened": False}
    try:
        app.root.update_idletasks()
        app.root.update()

        initial = app.surface.read_position(app.surface.target)
        _type_and_send(app, "انزل تحت")
        assert _pump_until(app, lambda: app.surface.read_position(app.surface.target) != initial)
        after_scroll = app.surface.read_position(app.surface.target)

        _type_and_send(app, "الصفحة التالية")
        assert _pump_until(app, lambda: app.surface.read_position(app.surface.target) >= after_scroll + 10)
        after_next_page = app.surface.read_position(app.surface.target)
        _type_and_send(app, "الصفحة السابقة")
        assert _pump_until(app, lambda: app.surface.read_position(app.surface.target) < after_next_page)
        after_previous_page = app.surface.read_position(app.surface.target)

        zoom_before = app.surface.read_zoom(app.surface.target)
        _type_and_send(app, "كبر")
        assert _pump_until(app, lambda: app.surface.read_zoom(app.surface.target) == zoom_before + 10)
        zoom_after_in = app.surface.read_zoom(app.surface.target)
        _type_and_send(app, "صغر")
        assert _pump_until(app, lambda: app.surface.read_zoom(app.surface.target) == zoom_before)

        # Exercise the application's audio-transcript entry point with fixed text;
        # the Vosk/WAV path is verified separately below for scroll.
        target_pipeline, target_source, selected_target = _select_target_fixture(app)
        audio_page_before = app.surface.read_position(app.surface.target)
        audio_page = app.controller.dispatch("الصفحة التالية", timestamp=time.monotonic())
        assert audio_page.kind == "staged"
        assert _pump_until(app, lambda: app.surface.read_position(app.surface.target) >= audio_page_before + 10)
        audio_page_after = app.surface.read_position(app.surface.target)
        assert app.controller.selected_target_id is None
        assert target_pipeline.close()

        target_pipeline, target_source, selected_target = _select_target_fixture(app)
        audio_zoom_before = app.surface.read_zoom(app.surface.target)
        audio_zoom = app.controller.dispatch("كبر", timestamp=time.monotonic())
        assert audio_zoom.kind == "staged"
        assert _pump_until(app, lambda: app.surface.read_zoom(app.surface.target) == audio_zoom_before + 10)
        audio_zoom_after = app.surface.read_zoom(app.surface.target)
        assert target_pipeline.close()
        app.hybrid_target_checkbutton.invoke()

        gesture_pipeline, gesture_source = _gesture_fixture(app, "navigation", 0.90)
        before_gesture_page = app.surface.read_position(app.surface.target)
        assert _pump_until(app, lambda: app.surface.read_position(app.surface.target) >= before_gesture_page + 10)
        after_gesture_page = app.surface.read_position(app.surface.target)
        assert gesture_pipeline.close()

        gesture_zoom_before = app.surface.read_zoom(app.surface.target)
        gesture_zoom_pipeline, _ = _gesture_fixture(app, "zoom", 0.90)
        assert _pump_until(app, lambda: app.surface.read_zoom(app.surface.target) == gesture_zoom_before - 10)
        gesture_zoom_after = app.surface.read_zoom(app.surface.target)
        assert gesture_zoom_pipeline.close()

        app._gesture_mode_buttons["scroll"].invoke()
        before_conflict = app.surface.read_position(app.surface.target)
        conflict_pipeline, _ = _gesture_fixture(app, "scroll", 0.61)
        _type_and_send(app, "انزل تحت")
        assert app.controller.clarification_options is not None
        assert _pump_until(app, lambda: bool(app._clarification_frame.winfo_manager()))
        app._clarification_buttons[0].invoke()
        assert _pump_until(app, lambda: app.controller.clarification_options is None)
        assert _pump_until(app, lambda: app.surface.read_position(app.surface.target) != before_conflict)
        after_clarification = app.surface.read_position(app.surface.target)
        assert conflict_pipeline.close()

        wav_path = PROJECT_ROOT / "testdata" / "vosk-hoda-smoke" / "02_scroll_down.wav"
        before_wav = app.surface.read_position(app.surface.target)
        with patch("multimodal_assistant.desktop_app.filedialog.askopenfilename", return_value=str(wav_path)):
            app.wav_button.invoke()
        assert _pump_until(
            app,
            lambda: app._audio is not None and not app._audio.running
            and app.surface.read_position(app.surface.target) != before_wav,
            timeout=20.0,
        )
        after_wav = app.surface.read_position(app.surface.target)

        before_stop = app.surface.read_position(app.surface.target)
        _type_and_send(app, "اطلع فوق")
        app.stop_button.invoke()
        app.root.update()
        late = app.controller.submit_text("انزل تحت", source="typed")
        assert late.kind == "stopped"
        assert _pump_until(app, lambda: app.surface.read_position(app.surface.target) == before_stop, timeout=0.5)
        after_stop = app.surface.read_position(app.surface.target)

        report.update({
            "viewport_initial": initial,
            "viewport_after_typed_scroll": after_scroll,
            "viewport_after_page_next_previous": [after_next_page, after_previous_page],
            "zoom": [zoom_before, zoom_after_in, app.surface.read_zoom(app.surface.target)],
            "audio_transcript_page": [audio_page_before, audio_page_after],
            "audio_transcript_zoom": [audio_zoom_before, audio_zoom_after],
            "gesture_selected_target": selected_target,
            "target_fixture_resources_closed": target_source.closed,
            "gesture_fixture_page": [before_gesture_page, after_gesture_page],
            "gesture_fixture_zoom": [gesture_zoom_before, gesture_zoom_after],
            "conflict_choice_viewport": [before_conflict, after_clarification],
            "wav_widget_viewport": [before_wav, after_wav],
            "late_after_stop": late.kind,
            "viewport_after_stop": after_stop,
            "wheel_or_global_input": False,
        })
        app.surface.close()
        print(json.dumps(report, ensure_ascii=True, separators=(",", ":")))
        return 0
    except Exception:
        if not app.controller.stopped:
            app.stop()
        app.surface.close()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
