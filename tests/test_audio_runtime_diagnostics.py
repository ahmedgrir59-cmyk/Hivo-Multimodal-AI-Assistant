"""Regression coverage for persistent local audio diagnostics."""
import unittest
from types import SimpleNamespace

from multimodal_assistant.desktop_app import AssistantDesktopApp


class AudioRuntimeDiagnosticsTests(unittest.TestCase):
    def test_vosk_transcript_remains_visible_after_later_status_updates(self):
        class Variable:
            value = ""
            def set(self, value): self.value = value

        app = SimpleNamespace(_audio_diagnostic_var=Variable())
        AssistantDesktopApp._record_audio_diagnostic(app, "audio:heard:يا هيفو انزل تحت")

        self.assertEqual(app._audio_diagnostic_var.value, "Vosk heard · يا هيفو انزل تحت")

    def test_microphone_failure_reason_remains_visible(self):
        class Variable:
            value = ""
            def set(self, value): self.value = value

        app = SimpleNamespace(_audio_diagnostic_var=Variable())
        AssistantDesktopApp._record_audio_diagnostic(app, "audio:failed:no-microphone-frames")

        self.assertEqual(app._audio_diagnostic_var.value, "Audio failure · no-microphone-frames")


if __name__ == "__main__":
    unittest.main()
