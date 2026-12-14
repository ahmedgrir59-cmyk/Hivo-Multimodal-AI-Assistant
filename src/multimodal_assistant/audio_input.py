"""Explicitly started local audio sources and a bounded Vosk utterance decoder.

No device, model, file, or optional package is opened/imported until its explicit
``start``/factory call. Audio is held only in a bounded in-memory chunk queue;
this module never writes or plays audio.
"""

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import queue
import threading
import time
import wave
from typing import Callable


@dataclass(frozen=True)
class AudioChunk:
    pcm16: bytes
    sample_rate_hz: int
    captured_at: float


class AudioReadKind(str, Enum):
    FRAME = "frame"
    TIMEOUT = "timeout"
    END_OF_STREAM = "end_of_stream"
    SOURCE_ERROR = "source_error"


@dataclass(frozen=True)
class AudioReadResult:
    kind: AudioReadKind
    chunk: AudioChunk | None = None
    reason: str | None = None


class WavAudioSource:
    """Explicit local mono PCM16 WAV reader with a maximum duration and chunk size."""

    def __init__(
        self,
        path: str | Path,
        *,
        chunk_frames: int = 4_000,
        max_duration_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = Path(path)
        self._chunk_frames = _positive_int(chunk_frames, "chunk_frames")
        self._max_duration = _positive_finite(max_duration_seconds, "max_duration_seconds")
        self._clock = clock
        self._wave: wave.Wave_read | None = None
        self._sample_rate = 0
        self.started = False
        self._eof = False
        self._remaining_frames = 0

    def start(self) -> None:
        if self.started:
            raise RuntimeError("WAV source is already started")
        wav_file = wave.open(str(self._path), "rb")
        try:
            if (
                wav_file.getnchannels() != 1
                or wav_file.getsampwidth() != 2
                or wav_file.getcomptype() != "NONE"
                or wav_file.getframerate() <= 0
            ):
                raise ValueError("WAV must be uncompressed mono PCM16 with a positive sample rate")
            duration = wav_file.getnframes() / wav_file.getframerate()
            if duration > self._max_duration:
                raise ValueError("WAV exceeds configured duration limit")
            self._sample_rate = wav_file.getframerate()
            self._wave = wav_file
            self._remaining_frames = wav_file.getnframes()
            self._eof = False
            self.started = True
        except Exception:
            wav_file.close()
            raise

    def read(self, timeout_seconds: float) -> AudioReadResult:
        _nonnegative_finite(timeout_seconds, "timeout_seconds")
        if not self.started or self._wave is None:
            return AudioReadResult(AudioReadKind.SOURCE_ERROR, reason="not-started")
        if self._eof:
            return AudioReadResult(AudioReadKind.END_OF_STREAM)
        if self._remaining_frames == 0:
            self._eof = True
            return AudioReadResult(AudioReadKind.END_OF_STREAM)
        wanted = min(self._chunk_frames, self._remaining_frames)
        pcm = self._wave.readframes(wanted)
        if len(pcm) != wanted * 2:
            # A valid header is not evidence that its advertised PCM exists.
            return AudioReadResult(AudioReadKind.SOURCE_ERROR, reason="truncated-wav-pcm")
        self._remaining_frames -= wanted
        timestamp = self._clock()
        if not _valid_time(timestamp):
            return AudioReadResult(AudioReadKind.SOURCE_ERROR, reason="invalid-clock")
        return AudioReadResult(
            AudioReadKind.FRAME,
            AudioChunk(pcm, self._sample_rate, timestamp),
        )

    def close(self) -> bool:
        wav_file, self._wave = self._wave, None
        self.started = False
        if wav_file is None:
            return True
        try:
            wav_file.close()
        except Exception:
            return False
        return True


class SoundDeviceAudioSource:
    """Push-to-start sounddevice microphone input using a bounded PCM16 queue.

    ``captured_at`` is the local monotonic time when the callback received the
    block; PortAudio stream time is not treated as the system monotonic clock.
    Callback status or queue overflow fails the source closed to avoid decoding
    a discontinuous transcript.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = 22_050,
        chunk_frames: int = 4_000,
        queue_limit: int = 8,
        device: int | str | None = None,
        sounddevice_module: object | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sample_rate = _positive_int(sample_rate_hz, "sample_rate_hz")
        self._chunk_frames = _positive_int(chunk_frames, "chunk_frames")
        self._queue: queue.Queue[AudioChunk] = queue.Queue(
            maxsize=_positive_int(queue_limit, "queue_limit")
        )
        self._device = device
        self._sounddevice = sounddevice_module
        self._clock = clock
        self._stream: object | None = None
        self._started = False
        self._error: str | None = None
        self._cleanup_failed = False
        self._callback_lock = threading.Lock()
        self._capture_token = None

    def start(self) -> None:
        if self._cleanup_failed:
            raise RuntimeError("microphone release unverified; restart required")
        if self._started:
            raise RuntimeError("microphone source is already started")
        sounddevice = self._sounddevice
        if sounddevice is None:
            from importlib import import_module

            sounddevice = import_module("sounddevice")
        self._sounddevice = sounddevice
        self._error = None
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        # Invalidate callbacks from a retired stream before stopping the native
        # device. A separate short lock protects the token and queue writes;
        # never hold it across native start/stop/close calls.
        token = object()
        with self._callback_lock:
            self._capture_token = token

        def callback(indata, frames, _time_info, status) -> None:
            with self._callback_lock:
                if self._capture_token is not token:
                    return
                if status:
                    self._error = "input-status"
                    return
                if frames != self._chunk_frames:
                    self._error = "unexpected-frame-count"
                    return
                try:
                    pcm = indata if isinstance(indata, bytes) else indata.tobytes()
                    timestamp = self._clock()
                    if not isinstance(pcm, bytes) or len(pcm) != frames * 2 or not _valid_time(timestamp):
                        self._error = "invalid-input-buffer"
                        return
                    self._queue.put_nowait(AudioChunk(pcm, self._sample_rate, timestamp))
                except queue.Full:
                    self._error = "audio-queue-overflow"
                except Exception:
                    self._error = "callback-error"

        try:
            stream = sounddevice.InputStream(
                samplerate=self._sample_rate,
                blocksize=self._chunk_frames,
                device=self._device,
                channels=1,
                dtype="int16",
                callback=callback,
            )
        except Exception:
            with self._callback_lock:
                self._capture_token = None
            raise
        self._stream = stream
        try:
            stream.start()
        except Exception:
            self.close()
            raise
        self._started = True

    def read(self, timeout_seconds: float) -> AudioReadResult:
        _nonnegative_finite(timeout_seconds, "timeout_seconds")
        if not self._started:
            return AudioReadResult(AudioReadKind.SOURCE_ERROR, reason="not-started")
        if self._error is not None:
            return AudioReadResult(AudioReadKind.SOURCE_ERROR, reason=self._error)
        try:
            chunk = self._queue.get(timeout=timeout_seconds)
        except queue.Empty:
            if self._error is not None:
                return AudioReadResult(AudioReadKind.SOURCE_ERROR, reason=self._error)
            return AudioReadResult(AudioReadKind.TIMEOUT)
        if self._error is not None:
            return AudioReadResult(AudioReadKind.SOURCE_ERROR, reason=self._error)
        return AudioReadResult(AudioReadKind.FRAME, chunk)

    @property
    def capture_error(self):
        with self._callback_lock:
            return self._error

    def close(self) -> bool:
        with self._callback_lock:
            self._capture_token = None
        stream, self._stream = self._stream, None
        self._started = False
        ok = True
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                ok = False
            try:
                stream.close()
            except Exception:
                ok = False
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._cleanup_failed = self._cleanup_failed or not ok
        return not self._cleanup_failed


@dataclass(frozen=True)
class TranscriptOutcome:
    transcript: str | None
    rejection_reason: str | None
    dispatch_result: object | None = None


class VoskUtteranceDecoder:
    """Bounded single-utterance PCM16 decoder; exact policy remains in dispatcher.

    Supply a recognizer created for a local model, or call ``from_local_model``
    explicitly to lazily import/load Vosk. At most one completed segment is
    accepted; every other transcript is passed once as a complete string to the
    existing exact-match dispatcher, which decides whether it is actionable.
    """

    def __init__(
        self,
        recognizer: object,
        dispatcher: object,
        *,
        sample_rate_hz: int,
        clock: Callable[[], float] = time.monotonic,
        max_duration_seconds: float = 8.0,
    ) -> None:
        self._recognizer = recognizer
        self._dispatcher = dispatcher
        self._sample_rate = _positive_int(sample_rate_hz, "sample_rate_hz")
        self._clock = clock
        self._max_duration = _positive_finite(max_duration_seconds, "max_duration_seconds")
        self._max_bytes = int(self._sample_rate * self._max_duration) * 2
        self._total_bytes = 0
        self._last_capture_at = None
        self._segments: list[str] = []
        self._rejection: str | None = None
        self._finished = False

    @classmethod
    def from_local_model(
        cls,
        model_path: str | Path,
        dispatcher: object,
        *,
        sample_rate_hz: int = 22_050,
        clock: Callable[[], float] = time.monotonic,
        max_duration_seconds: float = 8.0,
    ) -> "VoskUtteranceDecoder":
        path = Path(model_path)
        if not path.is_dir():
            raise FileNotFoundError(f"local Vosk model directory not found: {path}")
        from importlib import import_module

        vosk = import_module("vosk")
        model = vosk.Model(str(path))
        recognizer = vosk.KaldiRecognizer(model, sample_rate_hz)
        instance = cls(
            recognizer,
            dispatcher,
            sample_rate_hz=sample_rate_hz,
            clock=clock,
            max_duration_seconds=max_duration_seconds,
        )
        instance._model = model  # Keep the native model alive for the recognizer.
        return instance

    def feed(self, pcm16: bytes, *, sample_rate_hz: int, captured_at: float) -> None:
        if self._finished:
            raise RuntimeError("utterance is already finished")
        if not isinstance(pcm16, bytes) or not pcm16 or len(pcm16) % 2:
            raise ValueError("audio must be non-empty, even-length PCM16 bytes")
        if sample_rate_hz != self._sample_rate:
            raise ValueError("audio sample rate does not match recognizer")
        if not _valid_time(captured_at):
            raise ValueError("capture time must be finite and non-negative")
        if self._rejection is not None:
            return
        if self._last_capture_at is not None and captured_at < self._last_capture_at:
            self._rejection = "out-of-order-audio"
            return
        self._last_capture_at = captured_at
        self._total_bytes += len(pcm16)
        if self._total_bytes > self._max_bytes:
            self._rejection = "audio-duration-limit"
            return
        if bool(self._recognizer.AcceptWaveform(pcm16)):
            text = _result_text(self._recognizer.Result())
            self._segments.append(text)
            if len(self._segments) > 1:
                self._rejection = "multiple-completed-segments"

    def finish(self) -> TranscriptOutcome:
        if self._finished:
            raise RuntimeError("utterance is already finished")
        self._finished = True
        if self._rejection is not None:
            return TranscriptOutcome(None, self._rejection)
        if not self._total_bytes:
            return TranscriptOutcome(None, "empty-transcript")
        eof_text = _result_text(self._recognizer.FinalResult())
        if len(self._segments) > 1:
            return TranscriptOutcome(None, "multiple-completed-segments")
        if self._segments and not self._segments[0]:
            return TranscriptOutcome(None, "empty-completed-segment")
        transcript = " ".join(part for part in (*self._segments, eof_text) if part)
        if not transcript:
            return TranscriptOutcome(None, "empty-transcript")
        timestamp = self._clock()
        if not _valid_time(timestamp):
            return TranscriptOutcome(None, "invalid-dispatch-time")
        result = self._dispatcher.dispatch(transcript, timestamp=timestamp)
        return TranscriptOutcome(transcript, None, result)


def _result_text(raw: object) -> str:
    if not isinstance(raw, str):
        raise TypeError("Vosk result must be JSON text")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("text", ""), str):
        raise ValueError("Vosk result has no string text field")
    return parsed.get("text", "").strip()


def _positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_finite(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be finite and positive")
    try:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    except (OverflowError, TypeError):
        raise ValueError(f"{name} must be finite and positive") from None
    return float(value)


def _nonnegative_finite(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be finite and non-negative")
    try:
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    except (OverflowError, TypeError):
        raise ValueError(f"{name} must be finite and non-negative") from None
    return float(value)


def _valid_time(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except (OverflowError, TypeError, ValueError):
        return False
