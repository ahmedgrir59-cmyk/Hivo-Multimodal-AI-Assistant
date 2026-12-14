"""Regression coverage for ordered, nonblocking camera startup diagnostics."""
import hashlib
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from multimodal_assistant.desktop_app import AssistantDesktopApp, _CameraWorker
from multimodal_assistant.gesture_pipeline import (
    CapturedFrame, FrameReadKind, FrameReadResult, PipelineStepStatus,
)


class CameraRuntimeDiagnosticsTests(unittest.TestCase):
    def test_ready_measurement_is_retained_as_a_stable_ui_diagnostic(self):
        class Variable:
            value = ""
            def set(self, value): self.value = value

        app = SimpleNamespace(_camera_diagnostic_var=Variable())
        event = "camera:ready:open=12.3ms;model=456.7ms;first-frame=8.9ms;hand-detection=74.1ms;hands=1"

        AssistantDesktopApp._record_camera_diagnostic(app, event)

        self.assertEqual(
            app._camera_diagnostic_var.value,
            "Camera startup · open=12.3ms · model=456.7ms · first-frame=8.9ms · hand-detection=74.1ms · hands=1",
        )

    def test_camera_open_model_first_frame_and_inference_are_reported_separately(self):
        source = MagicMock()
        source.read.return_value = FrameReadResult(
            FrameReadKind.FRAME, CapturedFrame(1.0, object())
        )
        source.close.return_value = True

        class Provider:
            def __init__(self, path): pass
            def detect(self, frame, captured_at): return ()
            def close(self): return True

        class Pipeline:
            def __init__(self, *, source_factory, landmark_provider_factory, **kwargs):
                self.source_factory=source_factory
                self.provider_factory=landmark_provider_factory
            def resume(self):
                self.source=self.source_factory()
                self.provider=self.provider_factory()
            def process_next(self):
                frame=self.source.read(.1).frame
                self.provider.detect(frame.payload,frame.captured_at)
                return PipelineStepStatus.CLOSED
            def close(self):
                self.source.close()
                self.provider.close()
                return True

        with tempfile.TemporaryDirectory() as temporary:
            model=Path(temporary)/"hand.task"
            model.write_bytes(b"test-model")
            events=queue.Queue()
            worker=_CameraWorker(model,MagicMock(),events)
            with (
                patch("multimodal_assistant.desktop_app.HAND_MODEL_SHA256",hashlib.sha256(b"test-model").hexdigest()),
                patch("multimodal_assistant.desktop_app.GestureFramePipeline",Pipeline),
                patch("multimodal_assistant.camera_source.OpenCVCameraFrameSource",return_value=source),
                patch("multimodal_assistant.mediapipe_provider.MediaPipeHandLandmarkerProvider",Provider),
            ):
                worker._run()

        reported=list(events.queue)
        expected=("camera:opening-device","camera:device-open:","camera:model-loading",
                  "camera:model-loaded:","camera:tracking","camera:first-frame:",
                  "camera:first-inference:","camera:ready:")
        for marker in expected:
            self.assertTrue(any(event.startswith(marker) for event in reported),marker)
        self.assertLess(reported.index("camera:opening-device"),next(i for i,e in enumerate(reported) if e.startswith("camera:device-open:")))
        self.assertLess(next(i for i,e in enumerate(reported) if e.startswith("camera:device-open:")),reported.index("camera:model-loading"))
        self.assertLess(reported.index("camera:model-loading"),next(i for i,e in enumerate(reported) if e.startswith("camera:model-loaded:")))
        self.assertLess(next(i for i,e in enumerate(reported) if e.startswith("camera:model-loaded:")),next(i for i,e in enumerate(reported) if e.startswith("camera:first-frame:")))
        summary=next(event for event in reported if event.startswith("camera:ready:"))
        for measurement in ("open=","model=","first-frame=","hand-detection=","hands=0"):
            self.assertIn(measurement,summary)


if __name__ == "__main__":
    unittest.main()
