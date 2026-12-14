import json
import queue
import threading
import time
import unittest
from unittest.mock import patch

from multimodal_assistant.audio_input import AudioChunk, AudioReadKind, AudioReadResult
from multimodal_assistant.desktop_app import _AudioWorker


class FakeSource:
    def __init__(self, start_gate=None):
        self.closed = False
        self.close_calls = 0
        self.sent_frame = False
        self.start_gate = start_gate
        self.started = threading.Event()

    def start(self):
        self.started.set()
        if self.start_gate is not None:
            self.start_gate.wait(timeout=2.0)

    def read(self, _timeout):
        if not self.sent_frame:
            self.sent_frame = True
            return AudioReadResult(
                AudioReadKind.FRAME,
                AudioChunk(b"\x00\x00" * 8, 22050, time.monotonic()),
            )
        return AudioReadResult(AudioReadKind.END_OF_STREAM)

    def close(self):
        self.closed = True
        self.close_calls += 1
        return True


class FakeRecognizer:
    def AcceptWaveform(self, _pcm):
        return False

    def FinalResult(self):
        return json.dumps({"text": "انزل تحت"})


class FakeVosk:
    @staticmethod
    def KaldiRecognizer(_model, _rate):
        return FakeRecognizer()


class RecordingDispatcher:
    def __init__(self, source):
        self.source = source
        self.closed_when_dispatched = None
        self.calls = []

    def dispatch(self, transcript, *, timestamp):
        self.closed_when_dispatched = self.source.closed
        self.calls.append((transcript, timestamp))
        return type("Result", (), {"kind": "staged"})()


class DesktopAudioWorkerTests(unittest.TestCase):
    def test_source_is_closed_before_completed_transcript_can_dispatch(self):
        source = FakeSource()
        dispatcher = RecordingDispatcher(source)
        events = queue.Queue(maxsize=16)
        worker = _AudioWorker(lambda: source, dispatcher, events)

        with patch(
            "multimodal_assistant.desktop_app._load_local_vosk_model",
            return_value=(FakeVosk, object()),
        ):
            worker.start()
            worker._thread.join(timeout=2.0)

        self.assertFalse(worker.running)
        self.assertEqual(source.close_calls, 1)
        self.assertTrue(dispatcher.closed_when_dispatched)
        self.assertEqual(dispatcher.calls[0][0], "انزل تحت")

    def test_emergency_stop_discards_incomplete_utterance_without_dispatch(self):
        start_gate = threading.Event()
        source = FakeSource(start_gate)
        dispatcher = RecordingDispatcher(source)
        events = queue.Queue(maxsize=16)
        worker = _AudioWorker(lambda: source, dispatcher, events)

        with patch(
            "multimodal_assistant.desktop_app._load_local_vosk_model",
            return_value=(FakeVosk, object()),
        ):
            worker.start()
            self.assertTrue(source.started.wait(timeout=2.0))
            worker.request_stop()
            start_gate.set()
            worker._thread.join(timeout=2.0)

        self.assertFalse(worker.running)
        self.assertTrue(source.closed)
        self.assertEqual(dispatcher.calls, [])


if __name__ == "__main__":
    unittest.main()
