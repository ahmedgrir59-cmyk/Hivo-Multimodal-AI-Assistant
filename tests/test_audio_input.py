"""Deterministic tests for explicitly started local audio inputs."""

import json
import os
import tempfile
import unittest
import wave
from pathlib import Path

from multimodal_assistant.audio_input import (
    AudioReadKind,
    SoundDeviceAudioSource,
    VoskUtteranceDecoder,
    WavAudioSource,
)
from multimodal_assistant.contracts import CommandStatus, TargetLease
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.scroll_surface import AppOwnedScrollSurface
from multimodal_assistant.text_command_parser import EgyptianTextCommandParser
from multimodal_assistant.text_command_router import TextCommandRouter


class FakeDispatcher:
    def __init__(self):
        self.calls = []

    def dispatch(self, text, *, timestamp):
        self.calls.append((text, timestamp))
        return {"text": text}


class NoOpCaptionAdapter:
    def set_test_window_caption(self, _target, _caption):
        return True


class PausedPipeline:
    def __init__(self):
        self.paused = False

    def pause(self):
        self.paused = True
        return True


class FakeRecognizer:
    def __init__(self, endpoints=(), eof=""):
        self.endpoints = iter(endpoints)
        self.eof = eof
        self.accepted = []
        self.results = 0

    def AcceptWaveform(self, pcm):
        self.accepted.append(pcm)
        return next(self.endpoints, False)

    def Result(self):
        self.results += 1
        return json.dumps({"text": "انزل تحت"})

    def FinalResult(self):
        return json.dumps({"text": self.eof})


class FakeSoundDevice:
    def __init__(self):
        self.stream = None

    class Stream:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.started = False
            self.stopped = False
            self.closed = False

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

        def close(self):
            self.closed = True

    def InputStream(self, **kwargs):
        self.stream = self.Stream(**kwargs)
        return self.stream


class AudioInputTests(unittest.TestCase):
    def test_wav_source_is_explicit_and_emits_bounded_pcm16_chunks(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.wav"
            with wave.open(str(path), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(22050)
                output.writeframes(b"\x01\x00" * 5)
            source = WavAudioSource(path, chunk_frames=3, max_duration_seconds=1)
            self.assertFalse(source.started)
            source.start()
            first = source.read(0)
            second = source.read(0)
            eof = source.read(0)
            self.assertEqual(first.kind, AudioReadKind.FRAME)
            self.assertEqual(first.chunk.pcm16, b"\x01\x00" * 3)
            self.assertEqual(second.chunk.pcm16, b"\x01\x00" * 2)
            self.assertEqual(eof.kind, AudioReadKind.END_OF_STREAM)
            self.assertTrue(source.close())

    def test_wav_rejects_non_mono_or_non_pcm16(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.wav"
            with wave.open(str(path), "wb") as output:
                output.setnchannels(2)
                output.setsampwidth(1)
                output.setframerate(16000)
                output.writeframes(b"\x00\x00")
            source = WavAudioSource(path)
            with self.assertRaises(ValueError):
                source.start()

    def test_microphone_stream_is_not_created_until_start_and_closes(self):
        fake = FakeSoundDevice()
        source = SoundDeviceAudioSource(sounddevice_module=fake, sample_rate_hz=22050)
        self.assertIsNone(fake.stream)
        source.start()
        self.assertTrue(fake.stream.started)
        self.assertEqual(fake.stream.kwargs["channels"], 1)
        self.assertEqual(fake.stream.kwargs["dtype"], "int16")
        self.assertTrue(source.close())
        self.assertTrue(fake.stream.stopped)
        self.assertTrue(fake.stream.closed)

    def test_microphone_callback_is_bounded_and_reports_overflow(self):
        fake = FakeSoundDevice()
        source = SoundDeviceAudioSource(
            sounddevice_module=fake,
            sample_rate_hz=22050,
            chunk_frames=2,
            queue_limit=1,
            clock=lambda: 9.5,
        )
        source.start()
        callback = fake.stream.kwargs["callback"]
        callback(b"\x01\x00" * 2, 2, object(), None)
        callback(b"\x02\x00" * 2, 2, object(), None)
        self.assertEqual(source.read(0).kind, AudioReadKind.SOURCE_ERROR)
        self.assertEqual(source.read(0).kind, AudioReadKind.SOURCE_ERROR)
        source.close()

    def test_vosk_segments_are_assembled_once_and_exact_dispatcher_decides(self):
        recognizer = FakeRecognizer(endpoints=(True,), eof="")
        dispatcher = FakeDispatcher()
        decoder = VoskUtteranceDecoder(
            recognizer,
            dispatcher,
            sample_rate_hz=22050,
            clock=lambda: 10.0,
            max_duration_seconds=2,
        )
        decoder.feed(b"\x00\x00" * 4, sample_rate_hz=22050, captured_at=9.9)
        outcome = decoder.finish()
        self.assertEqual(outcome.transcript, "انزل تحت")
        self.assertIsNone(outcome.rejection_reason)
        self.assertEqual(dispatcher.calls, [("انزل تحت", 10.0)])
        self.assertEqual(recognizer.results, 1)

    def test_vosk_transcript_uses_exact_text_policy_and_existing_scroll_router(self):
        target = TargetLease("audio-test", os.getpid(), 101)
        surface = AppOwnedScrollSurface(target, initial_position=50)
        router = CommandRouter(
            target, NoOpCaptionAdapter(), scroll_surface=surface,
            dry_run=False, clock=lambda: 10.0,
        )
        pipeline = PausedPipeline()
        dispatcher = TextCommandRouter(
            EgyptianTextCommandParser(), router, target, pipeline
        )
        decoder = VoskUtteranceDecoder(
            FakeRecognizer(eof="انزل تحت"), dispatcher,
            sample_rate_hz=16000, clock=lambda: 9.9,
        )
        decoder.feed(b"\x00\x00", sample_rate_hz=16000, captured_at=9.8)
        outcome = decoder.finish()
        self.assertEqual(outcome.dispatch_result.command_result.status, CommandStatus.QUEUED)
        self.assertEqual(router.process_pending()[0].status, CommandStatus.SUCCEEDED)
        self.assertEqual(surface.read_position(target), 52)

        negative = VoskUtteranceDecoder(
            FakeRecognizer(eof="ما تطلعش فوق"), dispatcher,
            sample_rate_hz=16000, clock=lambda: 9.9,
        )
        negative.feed(b"\x00\x00", sample_rate_hz=16000, captured_at=9.8)
        rejected = negative.finish()
        self.assertIsNone(rejected.dispatch_result.event)
        self.assertEqual(router.process_pending(), [])
        self.assertEqual(surface.read_position(target), 52)

    def test_multiple_segments_and_oversize_audio_are_rejected_without_dispatch(self):
        dispatcher = FakeDispatcher()
        recognizer = FakeRecognizer(endpoints=(True, True), eof="انزل")
        decoder = VoskUtteranceDecoder(
            recognizer,
            dispatcher,
            sample_rate_hz=16000,
            clock=lambda: 2.0,
            max_duration_seconds=0.0005,
        )
        decoder.feed(b"\x00\x00" * 16, sample_rate_hz=16000, captured_at=1.0)
        outcome = decoder.finish()
        self.assertIsNone(outcome.transcript)
        self.assertEqual(outcome.rejection_reason, "audio-duration-limit")
        self.assertEqual(dispatcher.calls, [])

    def test_more_than_one_completed_segment_fails_closed(self):
        dispatcher = FakeDispatcher()
        recognizer = FakeRecognizer(endpoints=(True, True), eof="")
        decoder = VoskUtteranceDecoder(
            recognizer, dispatcher, sample_rate_hz=16000, clock=lambda: 2.0
        )
        decoder.feed(b"\x00\x00" * 8, sample_rate_hz=16000, captured_at=1.0)
        decoder.feed(b"\x00\x00" * 8, sample_rate_hz=16000, captured_at=1.1)
        outcome = decoder.finish()
        self.assertEqual(outcome.rejection_reason, "multiple-completed-segments")
        self.assertEqual(dispatcher.calls, [])

    def test_invalid_rate_odd_bytes_or_repeat_finish_fail_closed(self):
        dispatcher = FakeDispatcher()
        decoder = VoskUtteranceDecoder(
            FakeRecognizer(eof="انزل تحت"), dispatcher,
            sample_rate_hz=16000, clock=lambda: 2.0
        )
        with self.assertRaises(ValueError):
            decoder.feed(b"\x00\x00", sample_rate_hz=8000, captured_at=1.0)
        with self.assertRaises(ValueError):
            decoder.feed(b"\x00", sample_rate_hz=16000, captured_at=1.0)
        decoder.feed(b"\x00\x00", sample_rate_hz=16000, captured_at=1.0)
        decoder.finish()
        with self.assertRaises(RuntimeError):
            decoder.finish()


if __name__ == "__main__":
    unittest.main()
