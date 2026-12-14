"""Single-entrypoint Tk desktop app wiring local inputs through the safe router.

The UI is idle at startup. Camera, microphone, WAV, and models start only after
the matching button is used. External controls require separate explicit opt-in.
"""

from __future__ import annotations

import importlib.util
import os
from contextlib import nullcontext
from collections import deque
import hashlib
import importlib
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder
from pathlib import Path
import queue
import sqlite3
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk, messagebox, simpledialog
from .desktop_control import DesktopSession, PALETTE
from .win_desktop import NativeDesktop, configure_dpi
from .runtime_metrics import ResourceMonitor, PROFILES, VoiceGate, pcm_rms, effective_camera_profile, conversation_pressure

from .application_controller import ApplicationController
from .contracts import TargetLease
from .gesture_pipeline import DiagnosticIntentSink, GestureFramePipeline, PipelineStepStatus
from .gestures import GestureInterpreter, GestureIntent
from .router import CommandRouter
from .spoken_feedback import CACHE_VERSION, LocalSpeech
from .local_chat import ChatConfig, ChatJob
from .gpu_budget import GPUProbe, gpu_pressure
from .voice_session import VoiceSession, split_wake_command, is_sleep
from .personality import DEFAULT
from .voice_memory import VoiceMemory, local_memory_path, COMMANDS
from .device_index import installed_app_names
from .tk_scroll_demo import TkScrollableTestSurface


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HAND_MODEL = PROJECT_ROOT / "models-mediapipe" / "hand_landmarker.task"
VOSK_MODEL = PROJECT_ROOT / "models-g0" / "vosk-model-ar-mgb2-0.4"
BASE_VENV_SITE = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
HAND_MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
_VOSK_MODEL = None
_VOSK_MODULE = None
_VOSK_LOCK = threading.Lock()
_OVERLAY_FINDER = None


def _preview_ppm(rgb: bytes, width: int = 240, height: int = 160) -> bytes:
    """Tk's binary PPM header must contain real newlines."""
    if len(rgb) != width*height*3:
        raise ValueError("incorrect RGB preview size")
    return f"P6\n{width} {height}\n255\n".encode("ascii") + rgb


class _CaptionDisabled:
    def set_test_window_caption(self, _target, _caption):
        return False


class _IdlePipeline:
    def pause(self) -> bool:
        return True


class _IntentBridge:
    def __init__(self, controller: ApplicationController, stop=None) -> None:
        self._controller = controller
        self._stop = stop

    def emit(self, intent: GestureIntent) -> None:
        with self._controller._lock:
            if self._stop is None or not self._stop.is_set():
                self._controller.submit_gesture(intent)


class _CameraWorker:
    """Own the full native camera lifecycle on one worker thread.

    A synchronous VideoCapture.read() may ignore pipeline timeouts. The Tk
    owner only requests stop; this worker closes the pipeline after read exits.
    """

    def __init__(self, model_path: Path, controller: ApplicationController, events: queue.Queue[str]):
        self.profile = PROFILES["Eco"]
        self.preview = None
        self._model_path = model_path
        self._controller = controller
        self._events = events
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.first_inference_reported = False
        self.timings: dict[str, float | int] = {}

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            raise RuntimeError("camera worker already active")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="assistant-camera", daemon=True)
        self._thread.start()

    def request_stop(self) -> bool:
        if not self.running:
            return True
        self._stop.set()
        return "pending"  # request acknowledged; resource release follows read return

    def _run(self) -> None:
        pipeline: GestureFramePipeline | None = None
        try:
            from .camera_source import OpenCVCameraFrameSource
            from .gesture_pipeline import FrameReadKind
            from .mediapipe_provider import MediaPipeHandLandmarkerProvider

            if not self._model_path.is_file():
                raise FileNotFoundError("local Hand Landmarker model is missing")
            digest = hashlib.sha256(self._model_path.read_bytes()).hexdigest()
            if digest != HAND_MODEL_SHA256:
                raise ValueError("local Hand Landmarker model does not match the verified project asset")
            interpreter = GestureInterpreter(_IntentBridge(self._controller,self._stop), clock=time.monotonic, enable_palette=True)
            width, height, fps = self.profile
            worker = self
            class PreviewProvider(MediaPipeHandLandmarkerProvider):
                def detect(self, frame, captured_at):
                    started = time.perf_counter()
                    hands = super().detect(frame, captured_at)
                    if not worker.first_inference_reported:
                        worker.first_inference_reported = True
                        worker.timings["hand_detection_ms"] = (time.perf_counter()-started)*1000
                        worker.timings["hands"] = len(hands)
                        worker._put(f"camera:first-inference:{worker.timings['hand_detection_ms']:.1f}ms:{len(hands)}-hands")
                        worker._put(
                            "camera:ready:"
                            f"open={worker.timings.get('device_open_ms', float('nan')):.1f}ms;"
                            f"model={worker.timings.get('model_load_ms', float('nan')):.1f}ms;"
                            f"first-frame={worker.timings.get('first_frame_ms', float('nan')):.1f}ms;"
                            f"hand-detection={worker.timings['hand_detection_ms']:.1f}ms;hands={len(hands)}"
                        )
                    try:
                        import cv2
                        image = cv2.resize(frame, (240, 160))
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        worker.preview = (_preview_ppm(image.tobytes()), hands)
                    except Exception:
                        pass
                    return hands

            class TimedSource:
                def __init__(self):
                    worker._put("camera:opening-device")
                    started = time.perf_counter()
                    self.source = OpenCVCameraFrameSource(0, width=width, height=height, fps=fps)
                    worker.timings["device_open_ms"] = (time.perf_counter()-started)*1000
                    worker._put(f"camera:device-open:{worker.timings['device_open_ms']:.1f}ms")
                    self.first_frame_reported = False

                def read(self, timeout_seconds):
                    started = time.perf_counter()
                    result = self.source.read(timeout_seconds)
                    if result.kind == FrameReadKind.FRAME and not self.first_frame_reported:
                        self.first_frame_reported = True
                        worker.timings["first_frame_ms"] = (time.perf_counter()-started)*1000
                        worker._put(f"camera:first-frame:{worker.timings['first_frame_ms']:.1f}ms")
                        try:
                            import cv2
                            image = cv2.resize(result.frame.payload, (240, 160))
                            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                            worker.preview = (_preview_ppm(image.tobytes()), ())
                        except Exception:
                            pass
                    return result

                def close(self):
                    return self.source.close()

            def make_provider():
                worker._put("camera:model-loading")
                started = time.perf_counter()
                provider = PreviewProvider(self._model_path)
                worker.timings["model_load_ms"] = (time.perf_counter()-started)*1000
                worker._put(f"camera:model-loaded:{worker.timings['model_load_ms']:.1f}ms")
                return provider

            pipeline = GestureFramePipeline(
                source_factory=TimedSource,
                landmark_provider_factory=make_provider,
                interpreter=interpreter,
                diagnostic_sink=DiagnosticIntentSink(),
            )
            pipeline.resume()
            self._put("camera:tracking")
            while not self._stop.is_set():
                frame_start = time.monotonic()
                status = pipeline.process_next()
                if status in {
                    PipelineStepStatus.SOURCE_ERROR,
                    PipelineStepStatus.INFERENCE_ERROR,
                    PipelineStepStatus.END_OF_STREAM,
                    PipelineStepStatus.RESOURCE_CLEANUP_ERROR,
                    PipelineStepStatus.CLOSED,
                }:
                    self._controller.cancel_gesture_input()
                    self._put(f"camera:{status.value}")
                    return
                if status in (PipelineStepStatus.INVALID_FRAME, PipelineStepStatus.INVALID_LANDMARKS, PipelineStepStatus.TIMEOUT):
                    self._controller.cancel_gesture_input()
                if status == PipelineStepStatus.NO_HAND:
                    self._controller.cancel_gesture_input(clear_selection=False)
                    self.preview = (self.preview[0], ()) if self.preview and self.preview[1] else self.preview
                elif status == PipelineStepStatus.MULTIPLE_HANDS:
                    self._controller.cancel_gesture_input(clear_selection=True)
                    self._put("camera:multiple-hands-ignored")
                self._stop.wait(max(0, 1/self.profile[2] - (time.monotonic()-frame_start)))
        except Exception as exc:
            self._put(f"camera:failed:{type(exc).__name__}")
        finally:
            self.preview = None
            self._controller.cancel_gesture_input()
            if pipeline is not None:
                ok = pipeline.close()
                self._put("camera:closed" if ok else "camera:cleanup-failed")

    def _put(self, event: str) -> None:
        try:
            self._events.put_nowait(event)
        except queue.Full:
            pass


class _AudioEvent(str):
    """A bounded UI event with capture ownership; string-compatible diagnostics."""
    def __new__(cls, value, owner):
        event = super().__new__(cls, value)
        event.owner = owner
        return event


class _AudioWorker:
    """Explicit single-utterance WAV or microphone worker; audio remains in RAM."""

    def __init__(self, source_factory, controller: ApplicationController, events: queue.Queue[str], *, auto_end=False, calibrate=False, source_kind="audio", session_role=None, session_deadline=None, retain_transcript=True):
        self.personality = controller.personality if isinstance(controller, ApplicationController) else DEFAULT
        self.session_deadline = session_deadline
        self.session_role = session_role
        self.session_outcome = None
        self.feedback_retired = False
        self.last_transcript = None
        self.retain_transcript = retain_transcript
        self.wake_accepted = False
        self.completion_generation = None
        self.completion_question = None
        self.reply_key = None
        self.reply_text = None
        self.fact_reply_consumed = False
        self.engine_name = "Vosk"
        self.finalize_seconds = None
        self.listening = False
        self.source_kind = source_kind
        self.cleanup_failed = False
        self.auto_end = auto_end
        self.calibrate = bool(calibrate and auto_end)
        self.rms = 0.0
        self._source_factory = source_factory
        self._controller = controller
        self._events = events
        desktop = getattr(controller, "desktop", None)
        self._desktop_session = desktop if desktop is not None and desktop.enabled else None
        self._start_window = self._desktop_session.backend.active() if self._desktop_session else None
        self._audio_context = controller.audio_context() if isinstance(controller, ApplicationController) else None
        self._stop = threading.Event()
        self._finish = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            raise RuntimeError("audio worker already active")
        self._stop.clear()
        self._finish.clear()
        self._thread = threading.Thread(target=self._run, name="assistant-audio", daemon=True)
        self._thread.start()

    def finish_utterance(self) -> None:
        self._finish.set()

    def request_stop(self) -> bool | str:
        if not self.running:
            return True
        self._stop.set()
        return "pending"

    def _session_expired(self):
        return (self.session_role == "active" and self.session_deadline is not None
                and time.monotonic() >= self.session_deadline)

    def dispatch(self, transcript, *, timestamp):
        # Session control and command dispatch share the controller's lock, so
        # a profile/mode switch cannot interleave with wake or sleep decisions.
        if isinstance(self._controller, ApplicationController):
            with self._controller._lock:
                result = self._dispatch_locked(transcript, timestamp=timestamp)
                if result.kind != "cancelled" and result.message != "audio-context-changed-retry":
                    context = self._controller.audio_context()
                    self.completion_generation = context[0]
                    self.completion_question = AssistantDesktopApp._speech_question_identity(self.reply_key, context)
                return result
        return self._dispatch_locked(transcript, timestamp=timestamp)

    def _dispatch_locked(self, transcript, *, timestamp):
        from .application_controller import ApplicationEventResult
        if self._stop.is_set():
            return ApplicationEventResult("cancelled", "audio-worker-stopped")
        if self._session_expired():
            # An already decoded, exact live emergency-stop request must not
            # be dropped merely because recognition crossed the active deadline.
            # Cancellation of the worker itself still takes precedence above.
            if self.source_kind == "audio" and isinstance(self._controller, ApplicationController):
                from .text_command_parser import EgyptianTextCommandParser
                command = split_wake_command(transcript, self.personality.name)
                stop_text = transcript if command is None else command
                stop = EgyptianTextCommandParser().parse(stop_text, timestamp=timestamp)
                if stop is not None and stop.intent == "emergency_stop_request":
                    return self._controller.dispatch_captured_audio(stop_text, timestamp=timestamp,
                        context=self._audio_context, source=self.source_kind)
            return ApplicationEventResult("session-expired", "active-session-deadline")
        profile = self.personality
        if self.session_role is not None and self.source_kind != "audio":
            return ApplicationEventResult("rejected", "wake-session-requires-live-microphone")
        if isinstance(self._controller, ApplicationController) and (
                self._controller.personality != profile or (self._audio_context is not None and
                self._audio_context[:2] != self._controller.audio_context()[:2])):
            # A stale name cannot authorize a command. The exact emergency stop
            # is still permitted for an already active/one-shot live session.
            from .text_command_parser import EgyptianTextCommandParser
            stop = EgyptianTextCommandParser().parse(transcript, timestamp=timestamp)
            if self.source_kind == "audio" and self.session_role != "standby" and stop is not None and stop.intent == "emergency_stop_request":
                return self._controller.dispatch_captured_audio(transcript, timestamp=timestamp, context=self._audio_context, source=self.source_kind)
            return ApplicationEventResult("cancelled", "personality-changed-during-capture" if self._controller.personality != profile else "audio-context-changed-retry")
        wake_command = False
        if self.session_role == "standby":
            command = split_wake_command(transcript, profile.name)
            if command is None:
                return ApplicationEventResult("session-ignore", "wake-prefix-not-found")
            if not command:
                if self._audio_context is not None and self._controller.audio_context()[0] != self._audio_context[0]:
                    return ApplicationEventResult("cancelled", "audio-context-changed-retry")
                return ApplicationEventResult("session-wake", "wake-only")
            if is_sleep(command, profile.name):
                return ApplicationEventResult("session-ignore", "already-in-standby")
            transcript = command
            wake_command = True
            self.wake_accepted = True
        if self.session_role == "active":
            if is_sleep(transcript, profile.name):
                return ApplicationEventResult("session-sleep", "sleep-request")
            command = split_wake_command(transcript, profile.name)
            if command == "":
                if self._audio_context is not None and self._controller.audio_context()[0] != self._audio_context[0]:
                    return ApplicationEventResult("cancelled", "audio-context-changed-retry")
                return ApplicationEventResult("session-repeat-wake", "already-active")
            if command is not None:
                transcript = command
        read_only_question=False
        if isinstance(self._controller,ApplicationController) and self._controller.chat_enabled and self.source_kind=="audio":
            from .local_chat import question
            read_only_question=question(transcript) is not None
        if self._desktop_session is not None and not read_only_question:
            from .desktop_control import parse_desktop
            action = parse_desktop(transcript)
            # Don't retarget a spoken pointer/close/media action if the user
            # changes foreground windows during capture or decoding.
            from .text_command_parser import EgyptianTextCommandParser
            stop = EgyptianTextCommandParser().parse(transcript, timestamp=timestamp)
            if not (stop is not None and stop.intent == "emergency_stop_request") and (action is None or action.name not in ("open","focus","switch")):
                if self._desktop_session.backend.active() != self._start_window:
                    return ApplicationEventResult("rejected","foreground-changed-during-utterance")
        with getattr(self._controller, "_lock", nullcontext()):
            if self._stop.is_set():
                return ApplicationEventResult("cancelled", "audio-worker-stopped")
            if self._session_expired():
                return ApplicationEventResult("session-expired", "active-session-deadline")
            if self._audio_context is not None:
                result = self._controller.dispatch_captured_audio(transcript, timestamp=timestamp,
                                                                  context=self._audio_context, source=self.source_kind)
            else:
                result = self._controller.dispatch(transcript, timestamp=timestamp)
        memory_feedback = {"fact_proposed":"fact_confirm", "fact_saved":"fact_saved", "fact_missing":"fact_missing", "direction_required":"scroll_direction", "memory_proposed":"memory_confirm", "memory_saved":"memory_saved",
                           "memory_cancelled":"cancelled", "memory_failed":"failed", "profile_saved":"profile_saved", "profile_failed":"failed"}
        if result.kind == "profile_saved":
            self.profile_after = self._controller.personality
        if result.kind == "social":
            self.reply_key = result.message
        if result.kind == "fact_recalled":
            self.reply_key = "fact_recalled"
            self.reply_text = result.message
            self.reply_epoch = self._controller.chat_epoch
        if result.kind in memory_feedback:
            self.reply_key = memory_feedback[result.kind]
        if result.kind == "clarification_required":
            message = getattr(result, "message", "")
            if self._desktop_session is not None:
                self.reply_key = AssistantDesktopApp._desktop_question_key(message)
            else:
                self.reply_key = "clarify"
        if wake_command:
            # Stale context is not an ambiguous utterance and must not wake us.
            if getattr(result, "message", None) == "audio-context-changed-retry":
                self.wake_accepted = False
                return ApplicationEventResult("cancelled", result.message)
            if result.kind in ("staged", "clarification_required", "stopped", "succeeded", "sent", "palette", "duplicate", "cancelled", "memory_proposed", "memory_saved", "memory_cancelled", "memory_failed", "direction_required", "profile_saved", "profile_failed", "social", "chat_requested", "fact_proposed", "fact_saved", "fact_missing", "fact_recalled"):
                return ApplicationEventResult(
                    "session-wake-command", getattr(result, "message", "command-dispatched"),
                    getattr(result, "command_result", None),
                )
            return ApplicationEventResult(
                "session-wake-clarify", getattr(result, "message", "command-not-allowlisted"),
                getattr(result, "command_result", None),
            )
        return result

    def _run(self) -> None:
        source = None
        decoder = None
        try:
            self._put("audio:loading-local-model")
            from .audio_input import AudioReadKind, VoskUtteranceDecoder

            engine = os.environ.get("HIVO_ASR_ENGINE", "vosk").casefold()
            if engine == "whisper":
                from .whisper_backend import load_factory
                self.engine_name = "Whisper (experimental)"
                recognizer_factory = load_factory(os.environ.get("HIVO_WHISPER_MODEL_DIR"))
            elif engine == "egyptian":
                from .egyptian_asr import load_factory
                self.engine_name = "Egyptian Whisper"
                recognizer_factory = load_factory(os.environ.get("HIVO_EGYPTIAN_MODEL_DIR"), os.environ.get("HIVO_EGYPTIAN_PYTHON"), self._stop)
            elif engine == "vosk":
                vosk, model = _load_local_vosk_model()
                recognizer_factory = lambda rate: vosk.KaldiRecognizer(model, rate)
            else:
                raise ValueError("unsupported local ASR engine")
            if self._stop.is_set():
                return
            if self._session_expired():
                self._put("audio:routed:session-expired")
                return
            source = self._source_factory()
            if self._stop.is_set() or self._finish.is_set():
                return
            source.start()
            self.listening = True
            self._put("audio:calibrating-stay-quiet" if self.calibrate else "audio:listening")
            gate = VoiceGate()
            quiet_levels=[]
            calibration_duration=0.
            calibrated=not self.calibrate
            started = last_frame = time.monotonic()
            preroll = deque(maxlen=32)
            capture_rate = None
            while not self._stop.is_set() and not self._finish.is_set():
                if self._session_expired():
                    self._put("audio:routed:session-expired")
                    return
                if self.auto_end and (gate.speech or (self.session_role != "standby" and self.session_deadline != float("inf"))) and time.monotonic()-started > 8:
                    self._put("audio:rejected:no-voice-activity" if self.session_role=="active" and not gate.speech
                              else "audio:rejected:utterance-time-limit")
                    return
                result = source.read(0.1)
                if result.kind == AudioReadKind.TIMEOUT:
                    if self.session_role and time.monotonic()-last_frame > 5:
                        self._put("audio:failed:no-microphone-frames")
                        return
                    continue
                if result.kind == AudioReadKind.END_OF_STREAM:
                    if self.session_role:
                        self._put("audio:failed:unexpected-microphone-end")
                        return
                    break
                if result.kind == AudioReadKind.SOURCE_ERROR:
                    self._put(f"audio:failed:{result.reason or 'source-error'}")
                    return
                if result.kind != AudioReadKind.FRAME or result.chunk is None:
                    self._put("audio:failed:invalid-read-result")
                    return
                last_frame = time.monotonic()
                chunk = result.chunk
                if type(chunk.sample_rate_hz) is not int or not 16_000 <= chunk.sample_rate_hz <= 48_000:
                    self._put("audio:rejected:unsupported-sample-rate")
                    return
                if (not isinstance(chunk.pcm16, bytes) or not chunk.pcm16 or len(chunk.pcm16)%2
                        or len(chunk.pcm16)>chunk.sample_rate_hz*16):
                    self._put("audio:failed:invalid-input-buffer")
                    return
                if capture_rate is not None and capture_rate != chunk.sample_rate_hz:
                    self._put("audio:failed:sample-rate-changed")
                    return
                capture_rate = chunk.sample_rate_hz
                if not calibrated:
                    self.rms=pcm_rms(result.chunk.pcm16)
                    quiet_levels.append(self.rms)
                    calibration_duration+=len(result.chunk.pcm16)/(2*result.chunk.sample_rate_hz)
                    if calibration_duration>=.6:
                        if not gate.calibrate(quiet_levels):
                            self._put("audio:rejected:calibration-too-loud")
                            return
                        calibrated=True
                        started=time.monotonic()
                        self._put("audio:listening")
                    continue
                # Retain up to 0.8 seconds of bounded onset audio, independent of chunk size.
                if self.session_role and decoder is None:
                    preroll.append(chunk)
                    while len(preroll)>1 and sum(len(c.pcm16)/(2*c.sample_rate_hz) for c in preroll) > .8:
                        preroll.popleft()
                    self.rms, _ = gate.feed(chunk.pcm16, chunk.sample_rate_hz)
                    if not gate.speech:
                        if self.session_role == "standby" or self.session_deadline == float("inf"):
                            gate.elapsed = 0
                        elif gate.elapsed >= 7:
                            self._put("audio:rejected:no-voice-activity")
                            return
                        continue
                    gate.elapsed = sum(len(c.pcm16)/(2*c.sample_rate_hz) for c in preroll)
                    started = time.monotonic()
                    rate = chunk.sample_rate_hz
                    decoder = VoskUtteranceDecoder(recognizer_factory(rate), self, sample_rate_hz=rate)
                    for c in preroll:
                        decoder.feed(c.pcm16, sample_rate_hz=c.sample_rate_hz, captured_at=c.captured_at)
                    preroll.clear()
                    continue
                if decoder is None:
                    rate = result.chunk.sample_rate_hz
                    decoder = VoskUtteranceDecoder(
                        recognizer_factory(rate), self, sample_rate_hz=rate
                    )
                decoder.feed(
                    result.chunk.pcm16,
                    sample_rate_hz=result.chunk.sample_rate_hz,
                    captured_at=result.chunk.captured_at,
                )
                self.rms, done = gate.feed(result.chunk.pcm16, result.chunk.sample_rate_hz)
                if self.auto_end and done:
                    if not gate.speech:
                        self._put("audio:rejected:no-voice-activity")
                        return
                    if gate.elapsed >= 7 and gate.quiet < .8:
                        self._put("audio:rejected:utterance-time-limit")
                        return
                    break
            if not self._stop.is_set():
                if self._finish.is_set() and (not self.auto_end or not gate.speech or gate.quiet < .8):
                    self._put("audio:rejected:manual-finish-incomplete-utterance")
                    return
                # A future optional speech reply must never race with a still-open
                # microphone stream. Release capture before final STT dispatch.
                self.listening = False
                try:
                    source_closed = source.close()
                    capture_error = getattr(source, "capture_error", None)
                except Exception:
                    # A successful retry cannot prove an earlier native close was safe.
                    self.cleanup_failed = True
                    self._put("audio:cleanup-failed")
                    return
                finally:
                    source = None
                if not source_closed:
                    self.cleanup_failed = True
                    self._put("audio:cleanup-failed")
                    return
                self._put("audio:closed")
                if capture_error:
                    self._put("audio:failed:" + str(capture_error))
                    return
                if decoder is None or (self.auto_end and not gate.speech):
                    self._put("audio:rejected:no-voice-activity")
                    return
                if self._stop.is_set():
                    return
                decode_started = time.monotonic()
                outcome = decoder.finish()
                self.finalize_seconds = time.monotonic()-decode_started
                if outcome.transcript is None:
                    self._put(f"audio:rejected:{outcome.rejection_reason}")
                else:
                    if self.retain_transcript and not self.feedback_retired:
                        self.last_transcript = outcome.transcript[:120]
                        # Opt-in ephemeral UI diagnostic only; never written to disk.
                        self._put(f"audio:heard:{self.last_transcript}")
                    routed = getattr(outcome.dispatch_result, "kind", "dispatched")
                    self._put(f"audio:routed:{routed}")
        except Exception as exc:
            self._put(f"audio:failed:{type(exc).__name__}")
        finally:
            self.listening = False
            if source is not None:
                try:
                    self.cleanup_failed = not source.close()
                    self._put("audio:cleanup-failed" if self.cleanup_failed else "audio:closed")
                except Exception:
                    self.cleanup_failed = True
                    self._put("audio:cleanup-failed")

    def _put(self, event: str) -> None:
        if self.session_role and (event.startswith(("audio:routed:", "audio:rejected:", "audio:failed:")) or event=="audio:cleanup-failed"):
            self.session_outcome = event
            # Ordinary wake misses and silent turns must never trigger replies.
            if (self.session_role == "standby" and not event.startswith((
                    "audio:routed:session-wake-command", "audio:routed:session-wake-clarify"))) or event.endswith(("session-sleep", "session-expired", "no-voice-activity")):
                if not event.startswith("audio:failed:") and event != "audio:cleanup-failed":
                    return
        try:
            self._events.put_nowait(_AudioEvent(event, self))
        except queue.Full:
            pass


def _enable_local_vosk_overlay() -> None:
    """Resolve Vosk and missing pure-Python dependencies from the existing base venv.

    The recommended command runs in `.venv-mediapipe`; that environment owns
    NumPy/OpenCV/MediaPipe. Vosk is read from `.venv` without installing or
    copying packages. This scoped import finder never exposes the base venv root,
    so its conflicting OpenCV distribution is not importable or discoverable.
    """
    global _OVERLAY_FINDER
    if not BASE_VENV_SITE.is_dir():
        raise FileNotFoundError("project-local base Python dependencies are missing")
    if _OVERLAY_FINDER is None:
        allowed = frozenset({
            "vosk", "srt", "requests", "urllib3", "idna", "charset_normalizer",
            "certifi", "tqdm", "colorama",
        })

        class _Finder(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".", 1)[0] not in allowed:
                    return None
                search = path if path is not None else [str(BASE_VENV_SITE)]
                return PathFinder.find_spec(fullname, search, target)

        _OVERLAY_FINDER = _Finder()
        sys.meta_path.insert(0, _OVERLAY_FINDER)


def _load_local_vosk_model():
    """Load the verified local Vosk model once, on the first explicit audio start."""
    global _VOSK_MODEL, _VOSK_MODULE
    with _VOSK_LOCK:
        if _VOSK_MODEL is None:
            if not VOSK_MODEL.is_dir():
                raise FileNotFoundError("local Arabic Vosk model directory is missing")
            _enable_local_vosk_overlay()
            _VOSK_MODULE = importlib.import_module("vosk")
            _VOSK_MODEL = _VOSK_MODULE.Model(str(VOSK_MODEL))
        return _VOSK_MODULE, _VOSK_MODEL


class AssistantDesktopApp:
    def __init__(self, root: tk.Tk | None = None) -> None:
        self.root = root or tk.Tk()
        self.root.title("Multi Assistant")
        width = min(1150, max(780, self.root.winfo_screenwidth()-80))
        height = min(850, max(560, self.root.winfo_screenheight()-45))
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(540, 400)
        self.root.configure(bg="#111923")
        self._events: queue.Queue[str] = queue.Queue(maxsize=16)
        self._camera: _CameraWorker | None = None
        self._audio: _AudioWorker | None = None
        self._voice_session = VoiceSession()
        self._chat_config = ChatConfig.from_env()
        from .resident_worker import ResidentWorker
        self._chat_pool = ResidentWorker(idle_seconds=180)
        self._chat_job = None
        self._chat_request_id = None
        self._chat_history = deque(maxlen=2)
        self._chat_history_generation = None
        self._chat_history_at = 0.0
        self._chat_speech_id = None
        self._chat_early = None
        self._chat_tail = None
        self._barge = None
        self._barge_enabled = tk.BooleanVar(master=self.root,value=False)
        self._barge_fault = False
        self._app_scan_worker = None
        self._closing = False
        self._closing_at = None
        self._speech = LocalSpeech(cache_dir=PROJECT_ROOT / "voice-cache" / CACHE_VERSION, resident=True)
        self._memory_editing = False
        self.memory_error = None
        try:
            self.memory = VoiceMemory(local_memory_path())
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.memory = None
            self.memory_error = type(exc).__name__
        self._speech_quiet_until = 0.0
        self._speech_dialog_token = None
        self._speech_session_generation = None
        self.desktop = DesktopSession(NativeDesktop())
        self.monitor = ResourceMonitor()
        self._gpu_probe = GPUProbe()
        self._last_sample = 0
        self._profile = "Eco"
        self._hotkey_down = False
        self._desktop_last = None
        self._preview_ref = None
        self._preview_image = None
        self._speech_pending: str | None = None
        self._last_clarification = None
        self._gesture_target_bounds: tuple[float, float, float, float] | None = None

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#111923")
        style.configure("Card.TFrame", background="#1B2735")
        style.configure("TLabel", background="#111923", foreground="#EAF1F8", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 21), foreground="#F4F8FC")
        style.configure("Muted.TLabel", foreground="#9EADBD")
        style.configure("TButton", font=("Segoe UI Semibold", 10), padding=(9, 4), background="#23364A", foreground="#EAF1F8", borderwidth=0)
        style.map("TButton", background=[("active","#32516D")], foreground=[("disabled","#7D8998")])
        style.configure("TCheckbutton", background="#111923", foreground="#C9D8E6")
        style.map("TCheckbutton", background=[("active","#1B2735")])
        style.configure("Horizontal.TProgressbar", troughcolor="#223142", background="#38C7B1")
        style.configure("Stop.TButton", foreground="#FFFFFF", background="#9C2935", padding=(10, 4))
        style.map("Stop.TButton", background=[("active","#C43D49")], foreground=[("active","#FFFFFF")])

        header = ttk.Frame(self.root, padding=(16, 5, 16, 2))
        header.pack(fill="x")
        title_row=ttk.Frame(header)
        title_row.pack(fill="x")
        ttk.Label(title_row, text="Multi Assistant", style="Title.TLabel").pack(side="left")
        ttk.Button(title_row, text="الإعدادات", command=self._open_settings).pack(side="right")
        self.status = tk.StringVar(value="Idle · devices closed · actions limited to this app")
        self._technical_status_label = ttk.Label(header, textvariable=self.status, style="Muted.TLabel")
        self._technical_status_label.pack(anchor="w", pady=(2, 0))

        controls = ttk.Frame(self.root, padding=(16, 2, 16, 2))
        controls.pack(fill="x")
        self.camera_button = ttk.Button(controls, text="Start camera", command=self.start_camera)
        self.camera_button.pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="Pause camera", command=self.pause_camera).pack(side="left", padx=4)
        self.microphone_button = ttk.Button(controls, text="Start microphone", command=self.start_microphone)
        self.microphone_button.pack(side="left", padx=8)
        self.finish_audio_button = ttk.Button(controls, text="Finish audio", command=self.finish_audio)
        self.finish_audio_button.pack(side="left", padx=8)
        self.wav_button = ttk.Button(controls, text="Local WAV…", command=self.open_wav)
        self.wav_button.pack(side="left", padx=8)
        self.stop_button = ttk.Button(controls, text="EMERGENCY STOP", style="Stop.TButton", command=self.stop)
        self.stop_button.pack(side="right")

        modes = ttk.Frame(self.root, padding=(16, 0, 16, 2))
        modes.pack(fill="x")
        ttk.Label(modes, text="Gesture mode", style="Muted.TLabel").pack(side="left", padx=(0, 8))
        self._gesture_mode_label = tk.StringVar(value="Active: scroll")
        ttk.Label(modes, textvariable=self._gesture_mode_label, style="Muted.TLabel").pack(side="right")
        self._gesture_mode_buttons = {}
        for mode, label in (("scroll", "Scroll"), ("navigation", "Page navigation"), ("zoom", "Zoom")):
            button = ttk.Button(modes, text=label, command=lambda value=mode: self.set_gesture_mode(value))
            button.pack(side="left", padx=4)
            self._gesture_mode_buttons[mode] = button
        self._hybrid_target_var = tk.BooleanVar(value=False)
        self.hybrid_target_checkbutton = ttk.Checkbutton(
            modes,
            text="Hybrid · hand selects app content",
            variable=self._hybrid_target_var,
            command=self._toggle_hybrid_targeting,
        )
        self.hybrid_target_checkbutton.pack(side="left", padx=(14, 4))

        desktop_row = ttk.Frame(self.root, padding=(16, 1, 16, 2))
        desktop_row.pack(fill="x")
        self._desktop_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(desktop_row, text="Enable Windows control", variable=self._desktop_var,
                        command=self._toggle_desktop).pack(side="left")
        ttk.Button(desktop_row, text="Gesture palette", command=self._toggle_palette).pack(side="left", padx=8)
        ttk.Button(desktop_row, text="Context", command=lambda: self.set_gesture_mode("context")).pack(side="left", padx=4)
        ttk.Label(desktop_row, text="Profile").pack(side="left", padx=(15,4))
        self._profile_var = tk.StringVar(value="Auto")
        ttk.Combobox(desktop_row, textvariable=self._profile_var, values=("Auto","Eco","Balanced","Performance"),
                     state="readonly", width=13).pack(side="left")
        self._mirror_var=tk.BooleanVar(value=True)
        ttk.Checkbutton(desktop_row,text="Mirror pointer",variable=self._mirror_var,command=self._toggle_mirror).pack(side="left",padx=(8,0))
        self._pin_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(desktop_row,text="Pin panel",variable=self._pin_var,
                        command=lambda: self.root.attributes("-topmost", self._pin_var.get())).pack(side="left",padx=(8,0))
        calibration = ttk.Frame(self.root, padding=(16,0,16,2))
        calibration.pack(fill="x")
        ttk.Label(calibration,text="Pointer reach").pack(side="left")
        self._margin_var=tk.StringVar(value="10%")
        reach=ttk.Combobox(calibration,textvariable=self._margin_var,values=("0%","5%","10%","15%","20%","25%"),state="readonly",width=5)
        reach.pack(side="left",padx=(6,10))
        reach.bind("<<ComboboxSelected>>",lambda _event:self._toggle_mirror())
        ttk.Label(calibration,text="Windows: focus a supported app · Ctrl+Alt+M: listen · Ctrl+Alt+Esc: stop",style="Muted.TLabel").pack(side="left")
        self._resource_label = tk.StringVar(value="Measuring resources…")
        live = ttk.Frame(self.root, padding=(16,2,16,2))
        live.pack(fill="x")
        self._camera_canvas = tk.Canvas(live, width=240, height=160, bg="#1B2735", highlightthickness=0)
        self._camera_canvas.pack(side="left", padx=(0,16))
        self._camera_canvas.create_text(120,80,text="CAMERA OFF",fill="#9EADBD",font=("Segoe UI",11))
        panel = ttk.Frame(live)
        panel.pack(side="left",fill="both",expand=True)
        self._active_label=tk.StringVar(value="External control off · practice viewport")
        ttk.Label(panel,textvariable=self._active_label, style="Muted.TLabel").pack(anchor="w")
        ttk.Label(panel,textvariable=self._resource_label, style="Muted.TLabel").pack(anchor="w",pady=(3,0))
        self._camera_diagnostic_var=tk.StringVar(value="Camera startup · awaiting measurement")
        ttk.Label(panel,textvariable=self._camera_diagnostic_var,style="Muted.TLabel",
                  wraplength=650).pack(anchor="w",pady=(2,0))
        self._transcript_debug = tk.BooleanVar(value=False)
        self._audio_diagnostic_var=tk.StringVar(value="Audio diagnostic · awaiting microphone")
        ttk.Label(panel,textvariable=self._audio_diagnostic_var,style="Muted.TLabel",
                  wraplength=650).pack(anchor="w",pady=(2,0))
        self._command_label=tk.StringVar(value="أهلا بيك")
        ttk.Label(panel,textvariable=self._command_label,wraplength=620).pack(anchor="w",pady=(6,0))
        audio_header=ttk.Frame(panel)
        audio_header.pack(fill="x",pady=(8,2))
        ttk.Label(audio_header,text="AUDIO SIGNAL · RMS",style="Muted.TLabel").pack(side="left")
        self._calibrate_mic_var=tk.BooleanVar(value=False)
        ttk.Checkbutton(audio_header,text="Quiet calibration (0.6 s)",variable=self._calibrate_mic_var).pack(side="right")
        ttk.Checkbutton(audio_header,text="Show transcript (debug)",variable=self._transcript_debug,
                        command=self._toggle_transcript_debug).pack(side="right")
        self._rms_var=tk.DoubleVar(value=0)
        ttk.Progressbar(panel,variable=self._rms_var,maximum=100).pack(fill="x",pady=(0,4))
        self._palette_label=tk.StringVar(value="Open palm arms · point moves · pinch clicks · two fingers scroll")
        ttk.Label(panel,textvariable=self._palette_label,wraplength=650).pack(anchor="w",pady=(5,0))
        confirm_row=ttk.Frame(panel); confirm_row.pack(anchor="w")
        self._confirm_hint=ttk.Label(confirm_row,text="Confirm by voice / hand",style="Muted.TLabel")
        self._no_button=ttk.Button(confirm_row,text="Cancel close",command=lambda: self.desktop.choose_close(False))
        self._confirm_hint.pack(side="left",padx=(0,6)); self._no_button.pack(side="left")
        self._no_button.state(["disabled"])

        self._position_label = tk.StringVar(value="Viewport · loading")
        position_label = ttk.Label(self.root, textvariable=self._position_label, style="Muted.TLabel")
        position_label.pack(anchor="w", padx=16, pady=(1, 0))
        self._memory_prompt_var = tk.StringVar(value="")
        self._memory_prompt_label = ttk.Label(self.root, textvariable=self._memory_prompt_var, wraplength=740)
        self._target_label = tk.StringVar(value="Hybrid targeting · off")
        target_label = ttk.Label(self.root, textvariable=self._target_label, style="Muted.TLabel")
        target_label.pack(anchor="w", padx=16, pady=(0, 0))
        self.surface = TkScrollableTestSurface(self.root)
        target = self.surface.target
        self.router = CommandRouter(
            target, _CaptionDisabled(), scroll_surface=self.surface, dry_run=False,
        )
        self.controller = ApplicationController(
            target, self.router, self.surface, _IdlePipeline(),
            source_stoppers=(self._stop_workers,),
            target_selector=self._select_gesture_target,
            desktop=self.desktop,
            memory=self.memory,
            chat_enabled=self._chat_config is not None,
        )

        entry_frame = ttk.Frame(self.root, padding=(16, 2, 16, 2))
        entry_frame.pack(fill="x")
        self._entry_frame = entry_frame
        entry_hint = ttk.Label(entry_frame, text=("Arabic commands · افتح المفكرة / انزل تحت / كبر / اضغط / وقف" +
            (" · local chat: اسأل / اشرحلي" if self._chat_config is not None else " · local chat not configured")), style="Muted.TLabel")
        entry_hint.pack(anchor="w", pady=(0, 2))
        row = ttk.Frame(entry_frame)
        row.pack(fill="x")
        self.text_entry = ttk.Entry(row)
        self.text_entry.pack(side="left", fill="x", expand=True)
        self.text_entry.bind("<Return>", self._submit_typed)
        self.send_button = ttk.Button(row, text="إرسال", command=lambda: self._submit_typed(None))
        self.send_button.pack(side="left", padx=(8, 0))
        

        self._clarification_frame = ttk.Frame(self.root, padding=(16, 0, 16, 3))
        ttk.Label(self._clarification_frame, text="Conflicting commands · choose one to continue", style="Muted.TLabel").pack(anchor="w")
        choice_row = ttk.Frame(self._clarification_frame)
        choice_row.pack(fill="x", pady=(4, 0))
        self._clarification_buttons = []
        for index in range(2):
            button = ttk.Button(
                choice_row, text="Choose", command=lambda choice=index: self._resolve_clarification(choice)
            )
            button.pack(side="left", padx=(0, 8))
            self._clarification_buttons.append(button)

        footer = ttk.Frame(self.root, padding=(16, 2, 16, 4))
        footer.pack(fill="x", side="bottom")
        self._speech_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(footer, text="Local Arabic voice",
                        variable=self._speech_enabled, command=self._toggle_speech).pack(side="left")
        self._handsfree_var = tk.BooleanVar(value=False)
        self._wake_label = tk.StringVar(value="Hands-free · يا " + self.controller.personality.name)
        ttk.Checkbutton(footer, textvariable=self._wake_label, variable=self._handsfree_var,
                        command=self._toggle_handsfree).pack(side="left",padx=8)
        ttk.Button(footer,text="Background",command=self.root.iconify).pack(side="left",padx=4)
        self._voice_session_label = tk.StringVar(value="Voice session off")
        self._technical_session_label = ttk.Label(header,textvariable=self._voice_session_label,style="Muted.TLabel")
        self._technical_session_label.pack(anchor="w")
        self._speech_status = tk.StringVar(value="Voice feedback enabled" if not self.controller.personality_error else "Personality unavailable · defaults in use")
        ttk.Label(footer, textvariable=self._speech_status, style="Muted.TLabel").pack(side="right")

        # Reserve space for controls before giving remaining space to practice viewport.
        self.surface.container.pack_forget()
        self._layout_anchor = ttk.Frame(self.root)
        self._layout_anchor.pack(fill="x")
        self._advanced_widgets = (controls, modes, desktop_row, calibration, live, position_label, target_label, footer, self.surface.container)
        self._advanced_visible = False
        self._advanced_pack = {w: dict(w.pack_info()) for w in self._advanced_widgets if w.winfo_manager() == "pack"}
        for w in self._advanced_widgets:
            w.pack_forget()
        self._technical_status_label.pack_forget()
        self._technical_session_label.pack_forget()
        entry_hint.pack_forget()
        self._entry_hint = entry_hint
        self._main_panel = ttk.Frame(self.root, padding=(24, 18, 24, 12))
        self._main_panel.pack(fill="both", expand=True, before=entry_frame)
        self._main_state = tk.StringVar(value="الميكروفون مقفول")
        self._main_hint = tk.StringVar(value="اضغط ابدأ المحادثة لو عايز تتكلم، أو اكتب طلبك تحت.")
        ttk.Label(self._main_panel, text="◉", font=("Segoe UI", 54), foreground="#38C7B1").pack(pady=(4, 0))
        ttk.Label(self._main_panel, textvariable=self._main_state, style="Title.TLabel", anchor="center").pack(fill="x", pady=(3, 8))
        ttk.Label(self._main_panel, textvariable=self._main_hint, style="Muted.TLabel", wraplength=650, justify="center", anchor="center").pack(fill="x", pady=(0, 10))
        self._main_reply = ttk.Label(self._main_panel, textvariable=self._command_label, wraplength=650, justify="center", anchor="center")
        self._main_reply.pack(fill="x", pady=8)
        self._main_cancel = ttk.Button(self._main_panel, text="إلغاء إغلاق النافذة", command=lambda: self.desktop.choose_close(False))
        buttons = ttk.Frame(self._main_panel); buttons.pack(pady=8)
        self._main_voice_button = ttk.Button(buttons, text="ابدأ المحادثة", command=self._main_voice_toggle)
        self._main_voice_button.pack(side="left", padx=4)
        self._interrupt_button = ttk.Button(buttons, text="قاطع الرد", command=self._interrupt_conversation)
        self._main_camera_button = ttk.Button(buttons, text="الكاميرا", command=self._main_camera_toggle)
        self._main_camera_button.pack(side="left", padx=4)
        ttk.Button(buttons, text="إيقاف طوارئ", style="Stop.TButton", command=self.stop).pack(side="left", padx=4)
        self._direct_button = ttk.Button(self._main_panel, text="ابدأ كلام من غير نداء", command=self._activate_direct_voice)
        self._wake_notice = ""
        self._wake_misses = 0
        self.root.geometry(f"{min(width, 760)}x{min(height, 560)}")
        self.root.protocol("WM_DELETE_WINDOW", self._close_window)
        self.root.after(25, self._pump)

    def _open_settings(self):
        old = getattr(self, "_settings_menu", None)
        if old is not None: old.destroy()
        menu = self._settings_menu = tk.Menu(self.root, tearoff=False)
        menu.add_checkbutton(label="السماح بالتحكم في ويندوز", variable=self._desktop_var, command=self._settings_desktop)
        menu.add_checkbutton(label="الرد بصوت", variable=self._speech_enabled, command=self._toggle_speech)
        menu.add_checkbutton(label="مقاطعة بالصوت (مع سماعات الرأس فقط)",variable=self._barge_enabled,command=self._toggle_barge)
        menu.add_command(label="الاستماع بالنداء فقط", command=self._enable_wake_mode)
        menu.add_command(label="إيقاف الميكروفون", command=self._disable_handsfree)
        menu.add_separator()
        if self._chat_config:
            menu.add_command(label="محرك المحادثة: " + self._chat_config.model.name, state="disabled")
        menu.add_command(label="محرك السمع: " + os.environ.get("HIVO_ASR_ENGINE","vosk"), state="disabled")
        menu.add_command(label="الشخصية واسم النداء", command=self._show_personality)
        menu.add_command(label="الذاكرة", command=self._show_memory)
        menu.add_command(label="البرامج المسموح بها", command=self._show_apps)
        menu.add_command(label="إخفاء أدوات المطور" if self._advanced_visible else "أدوات المطور والكاميرا", command=self._toggle_advanced)
        try: menu.tk_popup(self.root.winfo_pointerx(), self.root.winfo_pointery())
        finally: menu.grab_release()

    def _toggle_barge(self):
        if self._barge_fault:self._barge_enabled.set(False);return
        if self._barge_enabled.get() and not messagebox.askyesno('مقاطعة الرد','استخدم سماعات رأس لمنع صدى صوت المساعد. سيبقى الميكروفون مفتوح أثناء الرد للتعرف على «وقف الرد» فقط. تفعّل الميزة؟',parent=self.root):
            self._barge_enabled.set(False)
        if not self._barge_enabled.get() and self._barge is not None:self._barge.request_stop()

    def _barge_source(self):
        # Load the Vosk model before opening the capture device, otherwise its
        # cold load can overflow the bounded microphone queue.
        from .runtime_metrics import memory
        free=memory()[1]
        if type(free) is int and free<3*1024**3:raise RuntimeError('interrupt memory budget')
        _load_local_vosk_model()
        return self._microphone_source()

    @staticmethod
    def _barge_recognizer(rate):
        vosk,model=_load_local_vosk_model()
        return vosk.KaldiRecognizer(model,rate)

    def _pump_barge(self):
        if not hasattr(self,'_barge_enabled') or self._barge_fault:return
        worker=self._barge
        active=(self._barge_enabled.get() and not self.controller.stopped and not self._closing and self._voice_session.state=='active'
                and (self._audio is None or (not self._audio.running and not self._audio.cleanup_failed))
                and (self._chat_blocks_audio() or getattr(self,'_chat_speech_id',None) is not None)
                and not getattr(self,'_memory_editing',False))
        if worker is not None:
            if worker.detected.is_set() and active and getattr(worker,'identity',None)==(self.controller.chat_epoch,self.controller._audio_generation):
                self._interrupt_conversation();active=False;worker.request_stop()
            if not active or getattr(worker,"identity",None)!=(self.controller.chat_epoch,self.controller._audio_generation):worker.request_stop()
            if worker.running:return
            if worker.cleanup_failed:
                self._barge_fault=True;self._barge_enabled.set(False);self._disable_handsfree();self.status.set('Interrupt microphone cleanup failed · restart required');return
            self._barge=None
            if worker.error:
                self._barge_enabled.set(False);self.status.set('Voice interrupt unavailable · '+worker.error);return
        if active:
            from .barge_in import BargeIn
            self._barge=BargeIn(self._barge_source,self._barge_recognizer)
            self._barge.identity=(self.controller.chat_epoch,self.controller._audio_generation)
            self._barge.start()

    def _settings_desktop(self):
        if self._desktop_var.get() and self._voice_session.state != "off":
            self._desktop_var.set(False)
            messagebox.showinfo("التحكم في ويندوز", "اقفل المحادثة الأول، وبعد ما الميكروفون يقفل فعّل التحكم، ثم افتح المحادثة تاني.", parent=self.root)
            return
        self._toggle_desktop()

    def _toggle_advanced(self):
        self._advanced_visible = not self._advanced_visible
        if self._advanced_visible:
            self._main_panel.pack_forget()
            self.root.geometry(f"{min(1150, self.root.winfo_screenwidth()-40)}x{min(850, self.root.winfo_screenheight()-55)}")
            for w in self._advanced_widgets:
                if w is self.surface.container:
                    w.pack(fill="both", expand=True, after=self._layout_anchor)
                elif w in self._advanced_pack:
                    options = dict(self._advanced_pack[w]); options.pop("in", None)
                    if w is self._advanced_widgets[-2]:
                        w.pack(**options)
                    else:
                        w.pack(before=self._layout_anchor, **options)
            self._technical_status_label.pack(anchor="w", pady=(2, 0))
            self._technical_session_label.pack(anchor="w")
            self._entry_hint.pack(anchor="w", pady=(0, 2), before=self.text_entry.master)
        else:
            for w in self._advanced_widgets: w.pack_forget()
            self._technical_status_label.pack_forget(); self._technical_session_label.pack_forget(); self._entry_hint.pack_forget()
            self._main_panel.pack(fill="both", expand=True, before=self._entry_frame)
            self.root.geometry("760x560")

    def _interrupt_conversation(self):
        # Only retire generated conversation, never enable the microphone or
        # grant consent, and never leave an interrupted action proposal live.
        if not (self._chat_blocks_audio() or getattr(self,"_chat_speech_id",None) is not None):
            return
        with self.controller._lock:
            self.controller.chat_epoch += 1
            self.controller.chat_request = None
            self.controller._semantic_action = None
            proposal=self.controller._memory_proposal
            if proposal is not None and getattr(proposal,"requires_readback",False):
                self.controller._memory_proposal=None
        if self._chat_job is not None:self._chat_job.cancel()
        self._chat_speech_id=None
        self._chat_tail=None
        self._speech_dialog_token=None
        self._speech_session_generation=None
        if self._speech_pending in ('chat_failed','fact_confirm'):
            self._speech_pending=None
            self._speech_pending_text=None
        self._speech.stop()
        self._speech_quiet_until=time.monotonic()+.35
        self._command_label.set("وقفت الرد.")
        if self._voice_session.state=="active":self._voice_session.renew(time.monotonic())

    def _main_camera_toggle(self):
        if self._camera is not None and self._camera.running: self.pause_camera()
        else:
            if not self._advanced_visible: self._toggle_advanced()
            self.start_camera()

    def _main_voice_toggle(self):
        if self._voice_session.state != "off": self._disable_handsfree()
        else: self._activate_direct_voice()

    def _enable_wake_mode(self):
        if self._voice_session.state != "off":
            self._disable_handsfree()
            self._main_hint.set("بعد إغلاق الميكروفون اختار الاستماع بالنداء مرة تانية.")
            return
        self._handsfree_var.set(True)
        self._toggle_handsfree()

    def _activate_direct_voice(self):
        # Explicit consent: continuous active microphone, without a wake name.
        if self.controller.stopped or self._memory_editing: return
        if self._voice_session.state == "off":
            self._handsfree_var.set(True)
            self._toggle_handsfree()
            if self._voice_session.state == "off": return
        elif self._voice_session.state == "active": return
        else:
            with self.controller._lock:
                if self._audio is not None:
                    self._audio.feedback_retired = True
                    self._audio.session_role = None
                    self._audio.last_transcript = None
                    self._audio.request_stop()
                self._clear_voice_context()
        self._voice_session.activate(time.monotonic(), continuous=True)
        self._wake_notice = ""
        self._queue_speech("wake")

    def _refresh_main(self):
        if not hasattr(self, "_main_state"): return
        session = self._voice_session
        worker = self._audio
        self._main_voice_button.configure(text="اقفل الميكروفون" if session.state != "off" else "ابدأ المحادثة")
        self._main_camera_button.configure(text="اقفل الكاميرا" if self._camera is not None and self._camera.running else "الكاميرا")
        if self.controller.stopped:
            state, hint = "تم إيقاف المساعد", "افتح البرنامج من جديد لاستئناف العمل."
        elif worker is not None and worker.cleanup_failed:
            state, hint = "مشكلة في الميكروفون", "اقفل البرنامج وافتحه تاني."
        elif self._speech.busy:
            state, hint = "برد عليك…", "الميكروفون متوقف مؤقتًا أثناء الرد. تقدر تقاطع الرد."
            if getattr(self,'_barge',None) is not None and self._barge.running:hint="مقاطعة صوتية فقط: قول وقف الرد."
        elif self._chat_blocks_audio():
            state, hint = "بفكر…", "المحادثة محلية، من غير إنترنت."
        elif session.state == "standby":
            state = "في انتظار النداء"
            hint = self._wake_notice or ("قول يا " + self.controller.personality.name + "، أو ابدأ كلام مباشرة.")
        elif session.state == "active":
            state = "سامعك" if worker is not None and worker.running and worker.listening else "بجهز الاستماع…"
            hint = "اتكلم من غير ما تناديني. قول نام للرجوع للنداء، أو اقفل الميكروفون."
        else:
            state, hint = "الميكروفون مقفول", "اضغط ابدأ المحادثة أو اكتب طلبك."
            if worker is not None and worker.running: hint = "الميكروفون بيقفل…"
        if self._speech_status.get() in ("Local voice unavailable", "Local Arabic voice unavailable or failed"):
            hint += " | الرد الصوتي غير متاح."
        if self.desktop.enabled and session.state == "active": hint += " | التحكم في ويندوز مسموح أثناء الاستماع."
        elif self.desktop.enabled and session.state == "off": hint += " | عند بدء المحادثة يمكن تنفيذ الأوامر المسموعة المسموح بها في ويندوز."
        if not self.desktop.enabled: hint += " | التحكم في ويندوز مقفول من الإعدادات."
        if not self._chat_config: hint += " | نموذج المحادثة غير مربوط."

        if session.state == "off" and (self.status.get().startswith("audio · failed") or "microphone/model error" in self._voice_session_label.get()):
            hint = "تعذر تشغيل الميكروفون أو نموذج التعرف. التفاصيل في أدوات المطور."
        if session.state == "off" and self._voice_session_label.get().startswith("Finish current audio"):
            hint = "الميكروفون لسه بيقفل، حاول تاني بعد ما يقفل."
        self._main_state.set(state); self._main_hint.set(hint)
        interrupt=getattr(self,"_interrupt_button",None)
        if interrupt is not None:
            if not self.controller.stopped and (self._chat_blocks_audio() or getattr(self,"_chat_speech_id",None) is not None):
                if not interrupt.winfo_manager():interrupt.pack(side="left",padx=4)
            else:interrupt.pack_forget()
        if session.state == "standby" and not self._advanced_visible:
            if not self._direct_button.winfo_manager(): self._direct_button.pack(pady=4)
        else: self._direct_button.pack_forget()
        with self.desktop.lock: confirm = bool(self.desktop.confirm)
        if confirm and not self._advanced_visible:
            if not self._main_cancel.winfo_manager(): self._main_cancel.pack(pady=4)
        else: self._main_cancel.pack_forget()

    def set_gesture_mode(self, mode: str) -> None:
        if self.controller.set_gesture_mode(mode):
            label = {"scroll": "scroll", "navigation": "page navigation", "zoom": "zoom", "context": "active application"}[mode]
            self._gesture_mode_label.set(f"Active: {label}")
            self.status.set(f"Gesture mode · {label}")

    def _toggle_hybrid_targeting(self) -> None:
        enabled = self._hybrid_target_var.get()
        if self._audio is not None and self._audio.running:
            self._hybrid_target_var.set(self.controller.hybrid_targeting)
            self.status.set("Finish the current utterance before switching Hybrid mode")
            return
        if not self.controller.set_hybrid_targeting(enabled):
            self._hybrid_target_var.set(False)
            return
        self.status.set(
            ("Hybrid target mode · point at the supported foreground app; then speak" if self.desktop.enabled else "Hybrid target mode · point within app content; then speak one exact command")
            if enabled else "Hybrid target mode off · voice and gesture modes are independent"
        )

    def _select_gesture_target(self, x: float, y: float) -> str | None:
        # This callback runs on the capture worker; consume only the immutable
        # geometry snapshot written by the Tk owner thread in _pump().
        bounds = self._gesture_target_bounds
        if bounds is None:
            return None
        left, top, right, bottom = bounds
        if left <= x <= right and top <= y <= bottom:
            return self.surface.target.target_id
        return None

    def _resolve_clarification(self, index: int) -> None:
        result = self.controller.resolve_clarification(index)
        self.status.set(self._describe_result(result.kind, result.message))

    @staticmethod
    def _action_label(action: str) -> str:
        return {
            "scroll_up": "Scroll up",
            "scroll_down": "Scroll down",
            "navigate_next": "Next page in this app",
            "navigate_previous": "Previous page in this app",
            "zoom_in": "Zoom in this app",
            "zoom_out": "Zoom out this app",
        }.get(action, "Unsupported action")

    def _toggle_speech(self) -> None:
        if not self._speech_enabled.get():
            self._speech_pending = None
            self._speech_pending_text = None
            self._speech_pending_epoch = None
            self._speech.stop()
            self._speech_quiet_until = time.monotonic()+0.35
        self._speech_status.set("Voice feedback enabled" if self._speech_enabled.get()
                                else "Voice feedback off")

    def _queue_speech(self, key: str, *, text=None, typed=False) -> None:
        if self._voice_session.state=="standby" and key not in ("wake","sleep") and not typed:
            worker = getattr(self, "_audio", None)
            if worker is None or getattr(worker, "session_role", None) != "standby" or not getattr(worker, "wake_accepted", False):
                return
        if (self._speech_enabled.get() and not self.controller.stopped
                and not (self._audio is not None and self._audio.cleanup_failed)):
            if isinstance(self.controller, ApplicationController):
                context = self.controller.audio_context()
                # A question is a particular dialogue instance, not merely a
                # key. Do not play an obsolete prompt for a later proposal.
                question = self._speech_question_identity(key, context)
                if key in ("memory_confirm", "fact_confirm", "scroll_direction") and question is None:
                    return
                self._speech_pending_dialog = question
                self._speech_pending_generation = context[0]
            self._speech_pending = key
            self._speech_pending_text = text if key=="fact_recalled" else None
            self._speech_pending_epoch = self.controller.chat_epoch if key=="fact_recalled" else None

    @staticmethod
    def _speech_question_identity(key, context):
        if key in ("memory_confirm","fact_confirm"):
            proposal=context[4]
            return proposal if proposal is not None and (key=="fact_confirm")== (getattr(proposal,"kind","alias")=="fact") else None
        if key == "scroll_direction":
            candidate = context[5]
            return candidate if candidate is not None and candidate[0] is None else None
        if key in ("clarify", "choose_app", "confirm_close", "gesture_confirm"):
            if key == "choose_app":
                return context[3]
            return context[2]
        return None

    def _poll_speech(self) -> None:
        previous_backend = self._speech.backend_name
        code = self._speech.poll()
        if (code is None and self._speech.backend_name != previous_backend
                and self._speech_enabled.get()):
            self._speech_status.set("Speaking: " + self._speech.backend_name)
        if code is not None:
            identity=getattr(self,"_chat_speech_id",None)
            if code==0 and identity is not None and isinstance(getattr(self,"controller",None),ApplicationController):
                self.controller.model_action_played(identity)
            self._chat_speech_id = None
            self._speech_quiet_until = time.monotonic()+0.35
            token, self._speech_dialog_token = getattr(self,"_speech_dialog_token",None), None
            generation, self._speech_session_generation = getattr(self,"_speech_session_generation",None), None
            controller = getattr(self,"controller",None)
            if token is not None and isinstance(controller,ApplicationController):
                controller.finish_dialog_speech(token,audible=code==0)
            session=getattr(self,"_voice_session",None)
            if (generation is not None and isinstance(controller,ApplicationController) and isinstance(session,VoiceSession)
                    and not controller.stopped and session.state=="active" and controller._audio_generation==generation):
                session.renew(time.monotonic())
        if code is not None and self._speech_enabled.get():
            self._speech_status.set("Voice ready" if code == 0 else
                                    "Local Arabic voice unavailable or failed")
    def _speech_blocks_audio(self) -> bool:
        # Poll before opening audio, including a process that exited between UI ticks.
        self._poll_speech()
        return (self._speech.busy or getattr(self._speech, "awaiting_poll", False) is True
                or self._speech_pending is not None or time.monotonic() < self._speech_quiet_until)

    def _pump_speech(self) -> None:
        if (getattr(self,"_chat_speech_id",None) is not None and isinstance(self.controller,ApplicationController)
                and (self.controller.stopped or self._chat_speech_id!=(self.controller.chat_epoch,self.controller._audio_generation))):
            self._speech.stop()
            self._chat_speech_id=None
            self._speech_quiet_until=time.monotonic()+0.35
        self._poll_speech()
        generation = getattr(self, "_speech_pending_generation", None)
        if self._speech_pending is not None and isinstance(self.controller, ApplicationController):
            context = self.controller.audio_context()
            question = getattr(self, "_speech_pending_dialog", None)
            epoch=getattr(self,"_speech_pending_epoch",None)
            if ((generation is not None and generation != context[0]) or
                    (epoch is not None and epoch != self.controller.chat_epoch) or
                    (question is not None and question is not self._speech_question_identity(self._speech_pending, context))):
                self._speech_pending = None
                self._speech_pending_generation = None
                self._speech_pending_dialog = None
                self._speech_pending_text = None
                self._speech_pending_epoch = None
        if not self._speech_enabled.get() or self.controller.stopped or (getattr(self, "_chat_job", None) is not None and self._chat_job.running):
            return
        if self._speech_pending is not None and not self._speech.busy and getattr(self._speech, "awaiting_poll", False) is not True and not (
            self._audio is not None and (self._audio.running or self._audio.cleanup_failed)
        ):
            key, self._speech_pending = self._speech_pending, None
            self._speech_pending_dialog = None
            started = False
            personalized = False
            text=getattr(self,"_speech_pending_text",None)
            self._speech_pending_text=None
            self._speech_pending_epoch=None
            if key=="fact_recalled":
                personalized=True
                if text: started=self._speech.speak_personalized("المعلومة المحفوظة هي "+text)
                if started: self._chat_speech_id=(self.controller.chat_epoch,self.controller._audio_generation)
            if key=="fact_confirm":
                proposal=self.controller.memory_proposal
                if proposal is not None and getattr(proposal,"requires_readback",False):
                    personalized=True
                    started=self._speech.speak_personalized("أحفظ إن "+proposal.phrase+" هو "+proposal.command+"؟ لو موافق قول احفظ المعلومة.")
                    if started:self._chat_speech_id=(self.controller.chat_epoch,self.controller._audio_generation)
            if key == "memory_confirm" and getattr(self._speech, "neural_configured", False) is True:
                from .neural_voice import memory_confirmation_text
                proposal = self.controller.memory_proposal
                phrase = memory_confirmation_text(proposal.command) if proposal is not None else None
                if phrase:
                    started = self._speech.speak_text(phrase, fallback_key=key)
            if not started and not personalized and isinstance(self.controller,ApplicationController):
                from .spoken_feedback import PROMPTS
                default = PROMPTS.get(key)
                if default is not None:
                    phrase = self.controller.personality.reply(key, default)
                    if phrase != default:
                        personalized = True
                        started = self._speech.speak_personalized(phrase)
            # LocalSpeech already tries the identical text on its fallback
            # backend. Never silently replace a failed custom greeting/title
            # with the default prompt: that would report the wrong preference.
            if not started and not personalized:
                started = self._speech.speak(key)
            if started and isinstance(self.controller,ApplicationController):
                self._speech_dialog_token=self.controller.hold_dialog_for_speech(key,45.)
                self._speech_session_generation=self.controller._audio_generation if self._voice_session.state=="active" else None
            if hasattr(self, "_main_reply") and key in ("wake", "hello", "identity", "thanks", "unknown", "sleep", "desktop_permission"):
                from .spoken_feedback import PROMPTS
                if key in PROMPTS: self._command_label.set(self.controller.personality.reply(key, PROMPTS[key]))
            self._speech_status.set(("Speaking: " + getattr(self._speech, "backend_name", "local")) if started else "Local voice unavailable")

    def start_camera(self) -> None:
        if self.controller.stopped:
            self.status.set("Stopped · relaunch the app to start a new session")
            return
        if self._camera is not None and self._camera.running:
            self.status.set("Camera already active")
            return
        if importlib.util.find_spec("mediapipe") is None:
            self.status.set("Camera unavailable in this Python environment · launch with .venv-mediapipe")
            return
        self._camera = _CameraWorker(HAND_MODEL, self.controller, self._events)
        self._camera.profile = PROFILES[self._profile]
        self.status.set("Opening camera on explicit request…")
        self._camera.start()

    def pause_camera(self):
        with self.controller._lock:
            if self._camera is not None:
                self._camera.request_stop()
            self.controller.cancel_gesture_input()
        with self.desktop.lock:
            self.desktop.palette = False
        self.status.set("Camera pause requested")

    @staticmethod
    def _microphone_source():
        from .audio_input import SoundDeviceAudioSource
        import sounddevice as sd
        default = int(sd.query_devices(kind="input")["default_samplerate"])
        for rate in dict.fromkeys((16_000,22_050,default,44_100,48_000)):
            if not 16_000 <= rate <= 48_000:
                continue
            try:
                sd.check_input_settings(channels=1,dtype="int16",samplerate=rate)
            except (sd.PortAudioError, ValueError):
                continue
            return SoundDeviceAudioSource(sample_rate_hz=rate, chunk_frames=rate//10)
        raise RuntimeError("no supported microphone sample rate")

    def _clear_voice_context(self):
        # Same lock ordering as controller mode changes.
        with self.controller._lock:
            self.controller._audio_generation += 1
            if self._speech_pending=="fact_recalled": self._speech_pending=None
            self._speech_pending_text = None
            self._speech_pending_epoch = None
            self._speech_dialog_token = None
            self._speech_session_generation = None
            self.controller._memory_proposal = None
            self.controller._correction_candidate = None
            self.controller._pending = self.controller._clarification_options = self.controller._clarification_at = None
            self.controller._clear_selected_target()
            self.desktop.reset_transient()

    def _disable_handsfree(self):
        self._voice_session.disable()
        self._handsfree_var.set(False)
        if getattr(self,"_barge",None) is not None:self._barge.request_stop()
        if self._audio is not None and self._audio.session_role:
            self._audio.feedback_retired = True
            self._audio.last_transcript = None
            self._audio.request_stop()
        self._clear_voice_context()
        self._speech_pending = None
        self._speech.stop()
        self._speech_quiet_until = time.monotonic()+.35
        self._voice_session_label.set("Voice session off · microphone releasing if active")
        if hasattr(self, "_audio_diagnostic_var"):
            self._audio_diagnostic_var.set("Audio diagnostic · session ended")

    def _toggle_handsfree(self):
        if not self._handsfree_var.get():
            self._disable_handsfree()
            return
        if getattr(self, "_memory_editing", False):
            self._handsfree_var.set(False)
            self._voice_session_label.set("Close Memory before enabling Hands-free")
            return
        if self.controller.stopped or (self._audio is not None and (self._audio.running or self._audio.cleanup_failed)):
            self._handsfree_var.set(False)
            self._voice_session_label.set("Finish current audio or restart before enabling hands-free")
            return
        # A finished capture belongs to the prior session, even when it
        # finished between disabling and the next UI pump.
        if self._audio is not None:
            self._audio.feedback_retired = True
            self._audio.session_role = None
        self._clear_voice_context()
        self._speech_enabled.set(True)
        self._toggle_speech()
        self._voice_session.enable()
        if hasattr(self, "_wake_notice"):
            self._wake_notice = ""; self._wake_misses = 0
        self._voice_session_label.set("Standby · local microphone on when ready · say يا " + self.controller.personality.name)

    def _pump_voice_session(self):
        session = self._voice_session
        if session.state=="off" or self.controller.stopped:
            return
        worker=self._audio
        if worker is not None and worker.running:
            return
        if worker is not None and worker.session_role:
            role, outcome=worker.session_role, worker.session_outcome
            worker.session_role=None  # consume completion exactly once
            if worker.cleanup_failed:
                outcome="audio:cleanup-failed"
            stale = False
            if (isinstance(self.controller, ApplicationController) and not worker.cleanup_failed
                    and isinstance(outcome, str) and outcome.startswith("audio:routed:")):
                stale = not self._audio_feedback_current(worker)
                if stale:
                    outcome = "audio:routed:cancelled"
                    worker.reply_key = None
            transition=session.consume(role,outcome,time.monotonic())
            if hasattr(self, "_wake_notice") and role == "standby" and not stale:
                if transition in ("wake", "wake-command", "wake-clarify"):
                    self._wake_notice = ""; self._wake_misses = 0
                elif isinstance(outcome, str) and (outcome == "audio:routed:session-ignore" or outcome.startswith("audio:rejected:")):
                    self._wake_misses += 1
                    self._wake_notice = "سمعت صوت، لكن معرفتش النداء. قول الاسم تاني أو ابدأ كلام مباشرة."
                    self._audio_diagnostic_var.set("Wake not recognized · " + outcome.split(":")[-1])
            if transition=="fault":
                self._disable_handsfree()
                self._voice_session_label.set("Hands-free stopped · microphone/model error · check status")
                return
            if not stale and session.state == "active" and transition not in ("sleep", "fault"):
                key = getattr(worker, "reply_key", None)
                if key:
                    if key=="fact_recalled":
                        self._consume_fact_reply(worker)
                    else: self._queue_speech(key)
                elif role == "active" and self._speech_pending is None:
                    # The bounded diagnostic queue may drop a terminal event.
                    # The worker's outcome, not the queue, is authoritative.
                    if outcome == "audio:routed:cancelled":
                        self._queue_speech("cancelled")
                    elif outcome == "audio:routed:rejected" or (
                        outcome.startswith("audio:rejected:") and not outcome.endswith(":no-voice-activity")
                    ):
                        self._queue_speech("unknown")
            if transition=="wake":
                self._clear_voice_context()
                self._queue_speech("wake")
            elif transition=="repeat-wake":
                self._queue_speech("wake")
            elif transition=="wake-clarify":
                # A specific desktop question or failure may already be queued.
                if self._speech_pending is None:
                    self._queue_speech("unknown")
            elif transition=="sleep":
                self._clear_voice_context()
                self._queue_speech("sleep")
        if self._chat_blocks_audio():
            self._voice_session_label.set("Local conversation · microphone paused")
            return
        if session.state=="active" and time.monotonic()>=session.deadline and not self._speech_blocks_audio():
            session.sleep()
            self._clear_voice_context()
            self._queue_speech("sleep")
        if self._speech_blocks_audio():
            self._voice_session_label.set(f"{session.state.title()} · microphone paused for speech")
            return
        if session.state=="active":
            if self.controller.pending_action is not None:
                return
            with self.desktop.lock:
                if self.desktop.pending is not None and self.desktop.pending[0].name!="move":
                    return
        if self._start_audio(self._microphone_source,auto_end=True,session_role=session.state):
            self._voice_session_label.set("Standby · say يا " + self.controller.personality.name + " when Listening appears" if session.state=="standby"
                else "Active · say a command or نام when Listening appears")

    def start_microphone(self) -> None:
        if getattr(self, "_memory_editing", False):
            return
        if self._voice_session.state!="off":
            self.status.set("Hands-free already manages the microphone")
            return
        if self._chat_blocks_audio():
            self.status.set("Local conversation · wait for reply or type a new request")
            return False
        if self._speech_blocks_audio():
            self.status.set("Wait for spoken feedback to finish before listening")
            return
        if self._start_audio(self._microphone_source, auto_end=True, calibrate=self._calibrate_mic_var.get()):
            self.status.set("Microphone opening · audio remains in bounded memory")

    def open_wav(self) -> None:
        if self._voice_session.state!="off":
            self.status.set("Disable hands-free before selecting WAV")
            return
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="Choose a local mono PCM16 WAV (16–48 kHz, up to 8 seconds)",
            filetypes=(("WAV audio", "*.wav"),),
        )
        if not selected:
            return
        try:
            from .audio_input import WavAudioSource
            path = Path(selected).resolve(strict=True)
            if self._start_audio(lambda: WavAudioSource(path, max_duration_seconds=8.0), source_kind="wav"):
                self.status.set(f"Processing selected WAV in memory: {path.name}")
        except Exception as exc:
            self.status.set(f"WAV unavailable: {type(exc).__name__}")

    def _start_audio(self, source_factory, *, auto_end=False, calibrate=False, source_kind="audio", session_role=None) -> bool:
        barge=getattr(self,"_barge",None)
        if getattr(self,"_barge_fault",False) or (barge is not None and (barge.running or barge.cleanup_failed)):return False
        if getattr(self, "_memory_editing", False):
            self.status.set("Close Memory before starting audio")
            return False
        if self.controller.stopped:
            self.status.set("Stopped · relaunch the app to start a new session")
            return False
        if self._audio is not None and self._audio.cleanup_failed:
            self.status.set("Audio cleanup failed · restart the assistant before using audio")
            return False
        if self._audio is not None and self._audio.running:
            self.status.set("An audio utterance is already active")
            return False
        if self._speech_blocks_audio():
            self.status.set("Wait for spoken feedback to finish before listening")
            return False
        self._audio = _AudioWorker(source_factory, self.controller, self._events, auto_end=auto_end, calibrate=calibrate, source_kind=source_kind, session_role=session_role,
                                   session_deadline=self._voice_session.deadline if session_role == "active" else None,
                                   retain_transcript=self._transcript_debug.get() if hasattr(self, "_transcript_debug") else False)
        self._audio.start()
        return True

    def finish_audio(self) -> None:
        if self._voice_session.state!="off":
            self.status.set("Disable hands-free to end automatic listening")
            return
        if self._audio is not None and self._audio.running:
            self._audio.finish_utterance()
            self.status.set("Finishing one utterance · partial text will not execute")

    def stop(self) -> None:
        result = self.controller.stop()
        probe=getattr(self,"_gpu_probe",None)
        if probe is not None:probe.close()
        self._voice_session.disable()
        self._handsfree_var.set(False)
        self._voice_session_label.set("Voice session off · emergency stop")
        self._speech_pending = None
        self._speech_pending_text = None
        self._speech_pending_epoch = None
        self._speech.stop()
        self.status.set(f"EMERGENCY STOP · {result.message}; pending commands cleared")

    def _stop_workers(self):
        pending = False
        chat = getattr(self, "_chat_job", None)
        if chat is not None:
            chat.cancel()
            pending = chat.running
        pool=getattr(self,"_chat_pool",None)
        if pool is not None:
            try: pool.abort()
            except RuntimeError: pending = True
        from .egyptian_asr import POOL as asr_pool
        try: asr_pool.abort()
        except RuntimeError: pending = True
        media=getattr(getattr(getattr(self,"desktop",None),"backend",None),"_media_job",None)
        if media is not None:
            media.cancel();pending=pending or not media.finished.is_set()
        for worker in (self._camera, self._audio, getattr(self,"_barge",None)):
            if worker is not None:
                result = worker.request_stop()
                pending = pending or result == "pending"
        if pending:
            return "pending"
        return True

    def _show_apps(self):
        names = installed_app_names()
        window = tk.Toplevel(self.root)
        window.title("Multi Assistant · discovered and approved applications")
        window.geometry("650x480")
        ttk.Label(window, text="Discovered Start menu and installed registry names (read only). Executable candidates below require explicit launch approval; they do not receive window-control permissions.", wraplength=620).pack(pady=8)
        entries = tk.Listbox(window,height=7)
        entries.pack(fill="both", expand=True, padx=10, pady=5)
        for name in names:
            entries.insert("end", name)
        from .approved_apps import discover_registered_executables, discover_install_executables
        from .shortcut_candidates import discover_shortcut_executables
        registry=getattr(self.desktop.backend,"approved_apps",None)
        if registry is None:return
        candidates=list(discover_registered_executables())
        choices=tk.Listbox(window,height=7,exportselection=False)
        choices.pack(fill="both",expand=True,padx=10,pady=5)
        for name,path in candidates:choices.insert("end",f"{name} — {path}")
        approved=tk.Listbox(window,height=4,exportselection=False)
        approved.pack(fill="x",padx=10,pady=5)
        def refresh():
            approved.delete(0,"end")
            for name in registry.names():approved.insert("end",name)
        def idle():
            return (not self.controller.stopped and not self.desktop.enabled and self._voice_session.state=="off" and not any(w is not None and w.running for w in (self._audio,self._camera)))
        def approve():
            selection=choices.curselection()
            if not selection or not idle():
                messagebox.showinfo("Apps","Select an executable candidate; stop devices and disable Windows control first.",parent=window);return
            name,path=candidates[selection[0]]
            name=simpledialog.askstring("App name","Name you will say to Multi Assistant (Arabic or English):",initialvalue=name,parent=window)
            if name is None or not idle():return
            if not messagebox.askyesno("Approve launch only",f"Allow Multi Assistant to launch (without arguments) this exact installed executable when you ask to open {name}?\n\n{path}\n\nChanges to this executable require new approval.",parent=window):return
            if not idle():return
            try:registry.approve(name,path,confirmed=True);refresh()
            except Exception as exc:messagebox.showerror("Apps",str(exc),parent=window)
        def revoke():
            selection=approved.curselection()
            if not selection or not idle():return
            name=approved.get(selection[0])
            if messagebox.askyesno("Revoke",f"Remove launch approval for {name}?",parent=window) and idle():
                try:registry.revoke(name);refresh()
                except Exception as exc:messagebox.showerror("Apps",str(exc),parent=window)
        buttons=ttk.Frame(window);buttons.pack(fill="x",padx=10,pady=6)
        def scan():
            if self._app_scan_worker is not None and self._app_scan_worker.is_alive():
                messagebox.showinfo("Apps","An installation scan is already running.",parent=window);return
            scan_button.configure(state="disabled")
            # Bounded read-only scan only after explicit request; no Tk calls in worker.
            result=queue.Queue(maxsize=1)
            def work():
                try: result.put((True,discover_install_executables()+discover_shortcut_executables()))
                except Exception as exc: result.put((False,type(exc).__name__))
            self._app_scan_worker=threading.Thread(target=work,daemon=True,name="hivo-app-inventory")
            self._app_scan_worker.start()
            def poll():
                if self._closing or not window.winfo_exists(): return
                try: ok,items=result.get_nowait()
                except queue.Empty:
                    self.root.after(100,poll);return
                scan_button.configure(state="normal")
                if not ok:
                    messagebox.showerror("Apps","Installation scan failed: "+items,parent=window);return
                known={(n,str(p).casefold()) for n,p in candidates}
                for name,path in items:
                    if (name,str(path).casefold()) not in known:
                        known.add((name,str(path).casefold()))
                        candidates.append((name,path));choices.insert("end",f"{name} — {path}")
            self.root.after(100,poll)
        scan_button=ttk.Button(buttons,text="Scan install folders",command=scan)
        scan_button.pack(side="left",padx=4)
        ttk.Button(buttons,text="Approve selected app",command=approve).pack(side="left")
        ttk.Button(buttons,text="Revoke selected approval",command=revoke).pack(side="left",padx=8)
        refresh()

    def _show_personality(self):
        if self.controller.stopped or self.desktop.enabled or self._voice_session.state != "off" or (self._audio and self._audio.running):
            self.status.set("Stop voice and disable Windows control before editing personality")
            return
        if self.memory is None:
            self.status.set("Local preferences unavailable")
            return
        window = tk.Toplevel(self.root)
        window.title("Personality · local preferences")
        profile = self.controller.personality
        ttk.Label(window, text="Arabic wake name, your preferred title, and wake reply. No permissions are changed.", wraplength=500).pack(padx=12,pady=8)
        fields = {}
        for field,label,value in (("name","Assistant name",profile.name),("address","Call me (without يا)",profile.address),("greeting","Wake reply",profile.greeting)):
            row=ttk.Frame(window);row.pack(fill="x",padx=12,pady=3)
            ttk.Label(row,text=label,width=23).pack(side="left")
            entry=ttk.Entry(row,width=28);entry.insert(0,value);entry.pack(side="left",fill="x",expand=True);fields[field]=entry
        def apply():
            if self.controller.stopped or self.desktop.enabled or self._voice_session.state!="off" or (self._audio and self._audio.running):
                messagebox.showerror("Personality","Stop voice first.",parent=window);return
            try:
                from .personality import Personality
                candidate=Personality(**{k:v.get().strip() for k,v in fields.items()})
                with self.controller._lock:
                    self.controller.personality=self.memory.save_personality(("replace",candidate),confirmed=True)
                    self.controller.personality_error=False
                    self.controller._audio_generation+=1
                self._clear_voice_context()
                self.status.set("Personality saved locally · say يا " + candidate.name)
                window.destroy()
            except (ValueError,OSError,sqlite3.Error) as exc:
                messagebox.showerror("Personality",str(exc),parent=window)
        ttk.Button(window,text="Save preferences",command=apply).pack(pady=10)
        window.transient(self.root)
        window.grab_set()

    def _show_memory(self):
        if self._memory_editing:
            return
        if self.controller.stopped or self._voice_session.state != "off" or (self._audio and self._audio.running):
            messagebox.showinfo("Memory", "Turn off Hands-free and finish audio before editing memory.", parent=self.root)
            return
        if self.memory is None:
            messagebox.showerror("Memory", "Local memory unavailable: " + str(self.memory_error), parent=self.root)
            return
        window = tk.Toplevel(self.root)
        window.title("Multi Assistant · personal command memory")
        window.geometry("520x420")
        window.transient(self.root)
        window.grab_set()
        self._memory_editing = True
        def closed():
            self._memory_editing = False
            window.destroy()
        window.protocol("WM_DELETE_WINDOW", closed)
        ttk.Label(window, text="Save only phrases you explicitly choose. Do not enter private information.", wraplength=480).pack(pady=8)
        phrase = ttk.Entry(window)
        if self._audio is not None and self._audio.last_transcript:
            phrase.insert(0, self._audio.last_transcript[:64])
        phrase.pack(fill="x", padx=12)
        command = ttk.Combobox(window, values=COMMANDS, state="readonly")
        command.current(0)
        command.pack(fill="x", padx=12, pady=6)
        entries = tk.Listbox(window)
        displayed = []
        def refresh():
            try:
                rows = self.memory.entries()
            except (OSError, sqlite3.Error) as exc:
                displayed.clear()
                entries.delete(0, "end")
                messagebox.showerror("Memory", "Cannot read local memory: " + type(exc).__name__, parent=window)
                return
            displayed[:] = rows
            entries.delete(0,"end")
            for a,c in rows:
                entries.insert("end", a + "  →  " + c)
        def save():
            if not messagebox.askyesno("Save", f"Remember {phrase.get()} → {command.get()}?", parent=window):
                return
            try:
                with self.controller._lock:
                    self.memory.save(phrase.get(),command.get(),confirmed=True)
                    self._clear_voice_context()
                refresh()
            except Exception as exc:
                messagebox.showerror("Memory", str(exc), parent=window)
        def remove():
            selection = entries.curselection()
            if selection and messagebox.askyesno("Delete", "Delete selected alias?", parent=window):
                try:
                    with self.controller._lock:
                        self.memory.delete(displayed[selection[0]][0])
                        self._clear_voice_context()
                    refresh()
                except Exception as exc:
                    messagebox.showerror("Memory", str(exc), parent=window)
        def clear():
            if messagebox.askyesno("Delete", "Delete all personal aliases?", parent=window):
                try:
                    with self.controller._lock:
                        self.memory.clear()
                        self._clear_voice_context()
                    refresh()
                except Exception as exc:
                    messagebox.showerror("Memory", str(exc), parent=window)
        ttk.Button(window, text="Save confirmed alias", command=save).pack(pady=4)
        entries.pack(fill="both",expand=True,padx=12,pady=4)
        ttk.Button(window,text="Delete selected",command=remove).pack(side="left",padx=12,pady=8)
        ttk.Button(window,text="Clear aliases",command=clear).pack(side="left",padx=6)
        def show_facts():
            child=tk.Toplevel(window);child.title("Saved facts · local only")
            child.geometry("620x360")
            ttk.Label(child,text="Explicitly confirmed information only. Local SQLite is not encrypted; do not store secrets.",wraplength=590).pack(pady=8)
            listing=tk.Listbox(child);listing.pack(fill="both",expand=True,padx=12,pady=6)
            rows=[]
            def reload():
                try: rows[:]=self.memory.fact_entries()
                except (OSError,sqlite3.Error) as exc:
                    messagebox.showerror("Facts",type(exc).__name__,parent=child);return
                listing.delete(0,"end")
                for k,v in rows:listing.insert("end",k+" = "+v)
            def delete_fact():
                selection=listing.curselection()
                if selection and messagebox.askyesno("Facts","Delete selected fact?",parent=child):
                    try: self.memory.delete_fact(rows[selection[0]][0],confirmed=True);reload()
                    except (OSError,ValueError,sqlite3.Error) as exc:messagebox.showerror("Facts",str(exc),parent=child)
            def clear_facts():
                if messagebox.askyesno("Facts","Delete all personal facts (not aliases)?",parent=child):
                    try:self.memory.clear_facts(confirmed=True);reload()
                    except (OSError,ValueError,sqlite3.Error) as exc:messagebox.showerror("Facts",str(exc),parent=child)
            ttk.Button(child,text="Delete selected fact",command=delete_fact).pack(side="left",padx=12,pady=8)
            ttk.Button(child,text="Clear facts",command=clear_facts).pack(side="left",padx=6)
            reload()
        ttk.Button(window,text="Saved facts",command=show_facts).pack(side="left",padx=6)
        refresh()

    def _submit_typed(self, _event) -> None:
        if not self.text_entry.get().strip(): return
        # A typed turn takes precedence over any pending generated chat audio.
        if getattr(self, "_chat_speech_id", None) is not None:
            self._speech.stop()
            self._chat_speech_id = None
            self._speech_quiet_until = time.monotonic()+0.35
        with self.controller._lock:
            if self._audio is not None and self._audio.running:
                self._audio.feedback_retired = True
                self._audio.session_role = None
                self._audio.request_stop()
            result = self.controller.submit_text(self.text_entry.get(), source="typed")
        self.text_entry.delete(0, "end")
        self.status.set(self._describe_result(result.kind, result.message))
        self._command_label.set(f"Typed · {result.kind} · {result.message}")
        feedback = {"fact_proposed":"fact_confirm", "fact_saved":"fact_saved", "fact_missing":"fact_missing", "direction_required":"scroll_direction", "rejected":"unknown", "cancelled":"cancelled", "memory_proposed":"memory_confirm",
                    "memory_saved":"memory_saved", "memory_cancelled":"cancelled", "memory_failed":"failed", "profile_saved":"profile_saved", "profile_failed":"failed"}
        if result.kind in feedback:
            self._queue_speech(feedback[result.kind], typed=True)
        elif result.kind == "social":
            from .spoken_feedback import PROMPTS
            self._command_label.set(self.controller.personality.reply(result.message, PROMPTS.get(result.message, result.message)))
            self._queue_speech(result.message, typed=True)
        elif result.kind == "fact_recalled":
            self._command_label.set(result.message)
            self._queue_speech("fact_recalled",text=result.message, typed=True)

    @staticmethod
    def _describe_result(kind: str, message: str) -> str:
        phrases = {
            "staged": "Command staged for source grouping",
            "duplicate": "Duplicate cross-source command ignored",
            "clarification_required": "Conflicting inputs · clarify before action",
            "direction_required": "تقصد سكرول لفوق ولا لتحت؟",
            "rejected": "لم أفهم الأمر · حاول مرة أخرى / No action",
            "cancelled": "Clarification cancelled",
            "stopped": "Emergency stop latched",
            "busy": "Previous action is awaiting the router tick",
        }
        return phrases.get(kind, message)

    def _pump(self) -> None:
        if self._closing:
            self._speech.poll()  # Enforce TTS timeout even while closing.
            alive = any(worker is not None and worker.running for worker in (self._camera, self._audio, getattr(self,"_barge",None))) or (
                getattr(self, "_chat_job", None) is not None and self._chat_job.running)
            media=getattr(getattr(getattr(self,"desktop",None),"backend",None),"_media_job",None)
            alive=alive or (media is not None and not media.finished.is_set())
            probe=getattr(self,"_gpu_probe",None)
            alive=alive or (probe is not None and probe.running)
            if alive or self._speech.busy or getattr(self._speech, "awaiting_poll", False) is True:
                if self._closing_at is not None and time.monotonic()-self._closing_at > 5:
                    self.status.set("A native device is still releasing · no new commands can run")
                self.root.after(50, self._pump)
                return
            self.surface.close()
            return
        self._pump_desktop()
        results = self.controller.tick()
        if results:
            self.status.set(f"{results[-1].status.value} · app-owned widget state {results[-1].observed_state}")
            self._queue_speech("done" if results[-1].status.value == "succeeded" else "failed")
        position = self.surface.read_position(self.surface.target)
        zoom = self.surface.read_zoom(self.surface.target)
        self._position_label.set(f"App-owned viewport · top line {position} · zoom {zoom}%")
        self._gesture_target_bounds = self.surface.normalized_target_bounds() if self.surface.container.winfo_ismapped() else None
        selected_target = self.controller.selected_target_id
        self.surface.set_target_selected(
            self.surface.target, selected_target == self.surface.target.target_id
        )
        if self.desktop.enabled:
            with self.desktop.lock:
                selected = self.desktop.selected
            self._target_label.set(("Hybrid · target selected: " + selected[0].app if selected else
                                    "Hybrid · point to move cursor and select foreground app, then speak")
                                   if self.controller.hybrid_targeting else "Windows · voice and gestures independent")
        elif not self.controller.hybrid_targeting:
            self._target_label.set("Hybrid targeting · off")
        elif selected_target is None:
            self._target_label.set("Hybrid target · none (point inside the content area)")
        else:
            self._target_label.set("Hybrid target · app content selected for 2 seconds")
        try:
            while True:
                event = self._events.get_nowait()
                if not self._accept_audio_event(event):
                    continue
                self._record_audio_diagnostic(event)
                if event.startswith("camera:ready:"):
                    self._record_camera_diagnostic(event)
                    self.status.set("Camera active · preview and hand tracking ready")
                elif event.startswith("audio:heard:"):
                    if self._transcript_debug.get():
                        self.status.set(f"{getattr(self._audio, 'engine_name', 'Vosk')} heard: {event[len('audio:heard:'):]}")
                elif event.startswith("audio:routed:"):
                    kind = event.split(":", 2)[2]
                    self.status.set(f"Audio route · {kind} · guarded command policy applied")
                    if self._audio is not None:
                        self._command_label.set(f"Voice · {kind}")
                    if kind in ("rejected", "cancelled") and self._speech_pending is None:
                        self._queue_speech("unknown" if kind == "rejected" else "cancelled")
                    if self._voice_session.state == "off" and self._speech_pending is None:
                        feedback = {"fact_proposed":"fact_confirm", "fact_saved":"fact_saved", "fact_missing":"fact_missing", "direction_required":"scroll_direction", "memory_proposed":"memory_confirm", "memory_saved":"memory_saved",
                                    "memory_cancelled":"cancelled", "memory_failed":"failed", "profile_saved":"profile_saved", "profile_failed":"failed"}
                        if kind in feedback:
                            self._queue_speech(feedback[kind])
                        elif kind == "social" and self._audio is not None and self._audio.reply_key:
                            self._queue_speech(self._audio.reply_key)

                elif event=="audio:calibrating-stay-quiet":
                    self.status.set("Microphone calibration · stay quiet until Listening appears")
                elif event=="audio:listening":
                    self.status.set("Listening · say يا " + self.controller.personality.name if self._voice_session.state=="standby"
                                    else "Listening · say one supported command")
                elif event.startswith("audio:loading-local-model"):
                    self.status.set("Loading configured local Arabic ASR model…")
                elif event=="audio:cleanup-failed":
                    self._speech_pending = None
                    self.status.set("Audio cleanup failed · audio and spoken feedback disabled until restart")
                elif event.startswith("audio:rejected:"):
                    self.status.set(f"Audio rejected · {event.split(':', 2)[2]}")
                    self._queue_speech("unknown")
                else:
                    self.status.set(event.replace(":", " · "))
        except queue.Empty:
            pass
        proposal = self.controller.memory_proposal
        if proposal is None:
            # The unknown utterance remains private; expose only how to correct it.
            candidate = self.controller.correction_pending
            if candidate is not None:
                self._memory_prompt_var.set("تقصد لفوق ولا لتحت؟" if candidate[0] is None else "لو هيفو مفهمكش، قول قصدي انزل تحت (مثلا)، وبعدها أكد الحفظ.")
                if not self._memory_prompt_label.winfo_manager():
                    self._memory_prompt_label.pack(fill="x", before=self._layout_anchor, padx=16)
            else:
                self._memory_prompt_label.pack_forget()
        else:
            confirmation="احفظ المعلومة" if proposal.kind=="fact" else "احفظ التعبير"
            method="اكتب" if getattr(proposal,"requires_readback",False) and not getattr(proposal,"audible",False) else "قول أو اكتب"
            self._memory_prompt_var.set(f"حفظ: {proposal.phrase} = {proposal.command} · {method} {confirmation} / إلغاء")
            if not self._memory_prompt_label.winfo_manager():
                self._memory_prompt_label.pack(fill="x", before=self._layout_anchor, padx=16)
        options = self.controller.clarification_options
        if options is not None and options != self._last_clarification:
            self._queue_speech("clarify")
        self._last_clarification = options
        if options is None:
            self._clarification_frame.pack_forget()
        else:
            for button, option in zip(self._clarification_buttons, options):
                button.configure(text=self._action_label(option.action))
            if not self._clarification_frame.winfo_manager():
                self._clarification_frame.pack(fill="x", before=self._layout_anchor)
            self.status.set("Conflicting sources · say الأول / التاني / إلغاء or choose a button")
        if self.controller.stopped:
            self._voice_session.disable()
            self._handsfree_var.set(False)
            self._voice_session_label.set("Voice session off · emergency stop")
            self._speech_pending = None
            self._speech.stop()
            self._desktop_var.set(False)
            active_workers = any(
                worker is not None and worker.running for worker in (self._camera, self._audio)
            )
            cleanup_failed = self._audio is not None and self._audio.cleanup_failed
            suffix = ("resources releasing" if active_workers else
                      "audio release unverified · restart required" if cleanup_failed else "sources closed")
            self.status.set(f"EMERGENCY STOP · latched · {suffix} · relaunch to resume")
        # Consume the completed turn before draining its speech response.
        self._pump_barge()
        self._pump_voice_session()
        if self._voice_session.state=="off" and self._audio is not None and not self._audio.running:
            self._consume_fact_reply(self._audio)
        self._pump_chat()
        self._pump_speech()
        self._refresh_main()
        self.root.after(25, self._pump)

    def _consume_fact_reply(self,worker):
        if (getattr(worker,"reply_key",None)!="fact_recalled" or getattr(worker,"fact_reply_consumed",False)):
            return
        worker.fact_reply_consumed=True
        text,worker.reply_text=getattr(worker,"reply_text",None),None
        if (text and not self.controller.stopped and not worker.cleanup_failed and not worker.feedback_retired
                and getattr(worker,"reply_epoch",None)==self.controller.chat_epoch and self._audio_feedback_current(worker)):
            self._command_label.set("Multi Assistant memory · "+text)
            self.status.set("Local saved fact recalled · no action")
            self._queue_speech("fact_recalled",text=text)

    def _chat_blocks_audio(self):
        if getattr(self, "_chat_config", None) is None:
            return False
        return self._chat_job is not None or self.controller.chat_request is not None or getattr(self,"_chat_tail",None) is not None

    def _pump_chat(self):
        if getattr(self, "_chat_config", None) is None:
            return
        controller = self.controller
        with controller._lock:
            generation = controller._audio_generation
            epoch = controller.chat_epoch
            stopped = controller.stopped
            request = controller.chat_request
            if request is not None and (stopped or request[:2] != (epoch, generation)):
                controller.chat_request = request = None
        if self._chat_speech_id is not None and (stopped or self._chat_speech_id != (epoch,generation)):
            self._speech.stop()
            self._chat_speech_id = None
            self._speech_quiet_until = time.monotonic()+0.35
        if stopped or self._chat_history_generation != generation or time.monotonic()-self._chat_history_at > 300:
            self._chat_history.clear()
            self._chat_history_generation = generation
        tail=getattr(self,'_chat_tail',None)
        if tail is not None:
            if stopped or tail[0]!=(epoch,generation): self._chat_tail=None
            elif not self._speech_blocks_audio():
                self._chat_tail=None
                if self._speech_enabled.get() and self._speech.speak_personalized(tail[1],conversational=True):
                    self._chat_speech_id=(epoch,generation)
                    self._speech_session_generation=generation if self._voice_session.state=='active' else None
        if self._chat_job is not None:
            job = self._chat_job
            current = not stopped and self._chat_request_id == (epoch, generation)
            gpu=getattr(self,"_gpu_probe",None)
            gpu_sample=gpu.current() if gpu is not None else None
            gpu_busy=getattr(job,"gpu_requested",False) and gpu_pressure(gpu_sample)
            if not current or conversation_pressure(self.monitor.available_bytes) or gpu_busy:
                job.cancel()
                if current:
                    self._speech.stop()
                    self._chat_tail=None
                    self.status.set("Local conversation cancelled · low available RAM/VRAM")
            if current and job.running and not job.cancelled.is_set() and getattr(self,'_chat_early',None) is None:
                partial=getattr(job,'partial',None)
                if isinstance(partial,str) and self._speech_enabled.get() and not self._speech_blocks_audio():
                    if self._speech.speak_personalized(partial,conversational=True):
                        self._chat_early=partial
                        self._chat_speech_id=(epoch,generation)
                        self._command_label.set(partial)
                        self._speech_session_generation=generation if self._voice_session.state=='active' else None
            if job.running:
                return
            early,self._chat_early=getattr(self,'_chat_early',None),None
            self._chat_job = None
            self._chat_request_id = None
            if current and not job.cancelled.is_set():
                if job.result is None or (early is not None and not job.result.startswith(early)):
                    if early is not None:self._speech.stop()
                    self.status.set("Local conversation unavailable · " + (job.error or "failed"))
                    self._command_label.set("معلش، الرد ما اكتملش. جرب تاني.")
                    self._queue_speech("chat_failed",typed=True)
                else:
                    proposed=getattr(job,"proposed_fact",None)
                    if proposed is not None and controller.offer_model_fact(epoch,generation,job.prompt,proposed):
                        self._command_label.set("Multi Assistant · " + proposed[0] + " = " + proposed[1])
                        self.status.set("Confirm personal fact · احفظ المعلومة")
                        self._queue_speech("fact_confirm")
                        if self._voice_session.state=="active":self._voice_session.renew(time.monotonic())
                        return
                    if not getattr(job,"semantic",False):
                        self._chat_history.append((job.prompt, job.result))
                        self._chat_history_at = time.monotonic()
                    proposal=controller.offer_model_action(epoch,generation,job.prompt,getattr(job,"action_code",None)) if getattr(job,"semantic",False) else None
                    reply=proposal or job.result
                    if getattr(job,"semantic",False) and controller.desktop is not None and not controller.desktop.enabled and getattr(job,"action_code",None) in ("NOTEPAD","CALCULATOR","FILES","CHROME","EDGE","POWERPOINT","VLC"):
                        from .spoken_feedback import PROMPTS
                        reply = PROMPTS["desktop_permission"]
                    self._command_label.set(reply)
                    self.status.set("Confirm proposed app · نفذ الاقتراح" if proposal else ("Local AI suggestion · issue command yourself" if getattr(job,"semantic",False) else "Local AI reply · no computer action executed"))
                    if hasattr(job,"started_at"):
                        decode_time = getattr(getattr(self,"_audio",None),"finalize_seconds",None)
                        self._audio_diagnostic_var.set(f"Local text generation: {time.monotonic()-job.started_at:.2f}s (load included if cold; excludes ASR/playback)" + (f" · last audio finalize: {decode_time:.2f}s" if isinstance(decode_time,(int,float)) else ""))
                    if early is not None:
                        remainder=reply[len(early):].strip()
                        if remainder:self._chat_tail=((epoch,generation),remainder)
                    elif self._speech_enabled.get() and not self._speech_blocks_audio():
                        if (self._speech.speak_personalized(reply) if getattr(job,"semantic",False) or getattr(job,"learn",False) else self._speech.speak_personalized(reply,conversational=True)):
                            self._chat_speech_id = (epoch,generation)
                            self._speech_session_generation = generation if self._voice_session.state=="active" else None
                        else:
                            self._speech_status.set("Local AI reply shown as text · voice unavailable or unsupported text")
                if self._voice_session.state=="active":
                    self._voice_session.renew(time.monotonic())
            return
        if stopped or request is None or (self._audio is not None and self._audio.running) or self._speech_blocks_audio():
            return
        if self._audio is not None and self._audio.cleanup_failed:
            with controller._lock:
                if controller.chat_request is request: controller.chat_request = None
            self.status.set("Audio cleanup failed · local conversation blocked until restart")
            return
        with controller._lock:
            if controller.chat_request is not request or controller.stopped:
                return
            controller.chat_request = None
        self._chat_request_id = request[:2]
        probe=getattr(self,"_gpu_probe",None)
        self._chat_job = ChatJob(self._chat_config, self._chat_history, request[2], system_cpu=self.monitor.system_cpu,
                                 semantic=len(request)>3 and request[3]=='semantic',learn=len(request)>3 and request[3]=='learn',gpu=probe.current() if probe is not None else None, pool=getattr(self,"_chat_pool",None),personality=controller.personality,stream=self._speech_enabled.get())
        self.status.set("Local conversation · generating read-only reply")

    def _record_camera_diagnostic(self, event: str) -> None:
        if event.startswith("camera:ready:"):
            measurements = event[len("camera:ready:"):].replace(";", " · ")
            self._camera_diagnostic_var.set(f"Camera startup · {measurements}")

    def _audio_feedback_current(self, worker):
        controller = getattr(self, "controller", None)
        if not isinstance(controller, ApplicationController):
            return True
        captured = getattr(worker, "_audio_context", None)
        generation = getattr(worker, "completion_generation", None)
        if generation is None and isinstance(captured, tuple):
            generation = captured[0]
        profile_matches = (getattr(worker, "personality", controller.personality) == controller.personality
                           or (getattr(worker, "reply_key", None) == "profile_saved"
                               and getattr(worker, "profile_after", None) == controller.personality))
        context = controller.audio_context()
        question = getattr(worker, "completion_question", None)
        return (profile_matches and (not isinstance(generation, int) or generation == context[0])
                and (question is None or question is self._speech_question_identity(getattr(worker, "reply_key", None), context)))

    def _accept_audio_event(self, event):
        if not isinstance(event, _AudioEvent):
            return True
        if event.owner is not self._audio:
            return False
        if event in ("audio:cleanup-failed", "audio:closed"):
            return True
        return not event.owner.feedback_retired and self._audio_feedback_current(event.owner)

    def _toggle_transcript_debug(self):
        if self._audio is not None:
            self._audio.retain_transcript = self._transcript_debug.get()
            if not self._audio.retain_transcript:
                self._audio.last_transcript = None
        if not self._transcript_debug.get():
            self._audio_diagnostic_var.set("Audio diagnostic · transcript hidden")
            self.status.set("Transcript display off")

    def _record_audio_diagnostic(self, event: str) -> None:
        if event.startswith("audio:heard:"):
            # Older diagnostic probes call this helper without a UI variable.
            debug = getattr(self, "_transcript_debug", None)
            if debug is None or debug.get():
                self._audio_diagnostic_var.set(f"{getattr(getattr(self, '_audio', None), 'engine_name', 'Vosk')} heard · {event[len('audio:heard:'):]}")
            else:
                self._audio_diagnostic_var.set("Audio diagnostic · transcript hidden")
        elif event.startswith("audio:failed:"):
            self._audio_diagnostic_var.set(f"Audio failure · {event[len('audio:failed:'):]}")
        elif event.startswith("audio:rejected:"):
            self._audio_diagnostic_var.set(f"Audio rejected · {event[len('audio:rejected:'):]}")

    def _toggle_desktop(self):
        enabled = self._desktop_var.get()
        if enabled and any(w is not None and w.running for w in (self._camera,self._audio)):
            self._desktop_var.set(False)
            self.status.set("Pause camera and finish audio before arming Windows control")
            return
        if not enabled and any(w is not None and w.running for w in (self._camera,self._audio)):
            # Stop rather than reroute an in-flight external command into practice.
            self.stop()
            self._desktop_var.set(False)
            return
        if not self.controller.set_desktop_enabled(enabled):
            self._desktop_var.set(False)
            self.status.set("Windows control unavailable or stopped")
            return
        self._gesture_mode_label.set(f"Active: {self.controller.gesture_mode}")
        self.status.set("Windows control armed · Ctrl+Alt+Esc stops · Ctrl+Alt+M listens" if enabled
                        else "Practice mode · external commands disabled")

    def _toggle_mirror(self):
        self.desktop.set_calibration(int(self._margin_var.get().rstrip("%"))/100,self._mirror_var.get())
        self.controller.cancel_gesture_input()

    def _toggle_palette(self):
        if self.desktop.enabled:
            with self.desktop.lock:
                self.desktop.palette = not self.desktop.palette

    @staticmethod
    def _desktop_question_key(message):
        return {"choose-app":"choose_app",
                "playback-state-unknown-use-explicit-toggle":"media_toggle",
                "pinch-to-confirm-close":"gesture_confirm"}.get(message,"confirm_close")

    def _pump_desktop(self):
        now=time.monotonic()
        backend=self.desktop.backend
        if backend.emergency_pressed() and not self.controller.stopped:
            self.stop()
        if self.desktop.enabled and backend.available:
            hotkey=all(backend.u.GetAsyncKeyState(v)&0x8000 for v in (0x11,0x12,0x4D))
            if hotkey and not self._hotkey_down:
                self.start_microphone()
            self._hotkey_down=hotkey
        result=self.desktop.pump()
        if result is not None:
            self.status.set(f"Windows · {result.kind} · {result.message}")
            if result.kind=="succeeded" and result.message!="cursor-position-verified": self._queue_speech("done")
            elif result.kind=="sent": self._queue_speech("sent")
            elif result.kind in ("failed","rejected"): self._queue_speech("failed")
        # Never acquire controller locks or call Tk while holding the desktop
        # lock: producers acquire controller -> desktop, in that order.
        with self.desktop.lock:
            last=self.desktop.last_result
            confirm=bool(self.desktop.confirm)
            close_app = self.desktop.confirm[1].app if confirm else ""
            ask_app = bool(self.desktop.ask_app)
            confirm_gesture = self.desktop.confirm_gesture
            palette, index = self.desktop.palette, self.desktop.index
            enabled = self.desktop.enabled
        if last.message=="playback-state-unknown-use-explicit-toggle" and not confirm:
            self._palette_label.set("Playback state unknown · say تشغيل أو إيقاف الفيديو to toggle explicitly")
        elif ask_app:
            self._palette_label.set("Which app? Notepad · Calculator · Explorer · Chrome · Edge · PowerPoint · VLC")
        elif confirm:
            self._palette_label.set("YES selected · open palm, then pinch to close; scroll up cancels" if confirm_gesture else
                                    f"Close {close_app}? Say نعم / لا; or scroll down, open palm, then pinch. Scroll up cancels.")
        elif palette:
            item=PALETTE[index]
            self._palette_label.set(f"PALETTE {index+1}/{len(PALETTE)} · {item.name} {item.value or ''} · scroll, open palm, then pinch")
        else:
            mode = self.controller.gesture_mode
            active = backend.active() if enabled and mode=="context" else None
            gesture = ("slides next/previous" if active and active.app=="powerpoint" else
                       "explicit play/pause toggle" if active and active.app=="vlc" else "scroll")
            if mode=="context":
                self._palette_label.set(f"Context: {gesture} · open palm arms · point moves · pinch clicks · fist opens palette")
            else:
                self._palette_label.set("Open palm arms · point moves · pinch clicks · two fingers scroll · hold fist for palette")
        if last!=self._desktop_last:
            self._desktop_last=last
            self._command_label.set(f"Windows · {last.kind} · {last.message}")
            if last.kind=="clarification_required":
                self._queue_speech(self._desktop_question_key(last.message))
            elif last.kind=="rejected" and last.message=="unknown-desktop-command":
                self._queue_speech("unknown")
        self._no_button.state(["!disabled"] if confirm else ["disabled"])
        if hasattr(self, "_wake_label"):
            label = "Hands-free · يا " + self.controller.personality.name
            if self._wake_label.get() != label: self._wake_label.set(label)
        if now-self._last_sample>=1:
            self._last_sample=now
            cpu,total,free,rss=self.monitor.sample()
            pool=getattr(self,"_chat_pool",None)
            try:
                pressure=type(free) is int and free<3*1024**3
                if pool is not None: pool.expire(pressure)
                if os.environ.get("HIVO_ASR_ENGINE")=="egyptian":
                    from .egyptian_asr import POOL as asr_pool
                    asr_pool.expire(pressure)
                if isinstance(self._speech,LocalSpeech): self._speech.expire(pressure)
            except RuntimeError:
                self.status.set("Local model cleanup failed · restart required")
            choice=self._profile_var.get()
            self._profile=effective_camera_profile(self.monitor,choice,total,free,self.monitor.system_cpu)
            cpu_label=f"{cpu:.1f}%" if cpu is not None else "N/A"
            ram_label=f"{rss/1024**2:.0f} MB" if rss is not None else "N/A"
            system_label=f"{self.monitor.system_cpu:.0f}%" if self.monitor.system_cpu is not None else "N/A"
            free_label=f"{free/1024**3:.1f} GB" if free is not None else "N/A"
            chat_label=" · local AI child active" if getattr(self,"_chat_job",None) is not None and self._chat_job.running else ""
            probe=getattr(self,"_gpu_probe",None)
            if probe is not None:probe.poll()
            gpu=probe.current() if probe is not None else None
            gpu_label=f" · NVIDIA GPU {gpu.utilization}% / free VRAM {gpu.free_mib} MB" if gpu is not None else " · GPU N/A"
            self._resource_label.set(f"{self._profile} · CPU {cpu_label} app / {system_label} system · RSS {ram_label} · free RAM {free_label}{chat_label}{gpu_label}")
            if self._camera is not None: self._camera.profile=PROFILES[self._profile]
            active=backend.active() if self.desktop.enabled else None
            self._active_label.set(f"Windows armed · {active.app if active else 'no supported foreground'}" if self.desktop.enabled
                                   else "Practice mode · external control off")
        self._rms_var.set(min(100, self._audio.rms*300) if self._audio is not None and self._audio.running else 0)
        if self._camera is not None and self._camera.running:
            preview=self._camera.preview
            if preview is not None and preview is not self._preview_ref:
                self._preview_ref=preview
                raw,hands=preview
                try:
                    self._preview_image=tk.PhotoImage(data=raw,format="PPM")
                    c=self._camera_canvas
                    c.delete("all"); c.create_image(0,0,image=self._preview_image,anchor="nw")
                    for hand in hands:
                        for point in hand:
                            x,y=point.x*240,point.y*160
                            c.create_oval(x-2,y-2,x+2,y+2,fill="#38C7B1",outline="")
                except tk.TclError:
                    pass
        elif self._preview_ref is not None:
            self._preview_ref=self._preview_image=None
            self._camera_canvas.delete("all")
            self._camera_canvas.create_text(120,80,text="CAMERA OFF",fill="#9EADBD")

    def _close_window(self) -> None:
        if self._closing:
            return
        if not self.controller.stopped:
            self.stop()
        self._closing = True
        self._closing_at = time.monotonic()
        self.status.set("Releasing local sources before closing…")
        # Existing UI pump owns shutdown; do not create a second timer chain.

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    configure_dpi()
    app = AssistantDesktopApp()
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
