"""No-device WAV -> Vosk -> Hybrid controller -> app-owned surface diagnostic."""

from importlib.metadata import distributions
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from multimodal_assistant.application_controller import ApplicationController
from multimodal_assistant.audio_input import AudioReadKind, VoskUtteranceDecoder, WavAudioSource
from multimodal_assistant.contracts import TargetLease
from multimodal_assistant.gesture_pipeline import (
    CapturedFrame,
    DiagnosticIntentSink,
    FrameReadKind,
    FrameReadResult,
    GestureFramePipeline,
    PipelineStepStatus,
)
from multimodal_assistant.gestures import GestureIntent, GestureInterpreter, Landmark
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.scroll_surface import AppOwnedScrollSurface


ROOT = Path(__file__).resolve().parents[1]
WAV_PATH = ROOT / "testdata" / "vosk-hoda-smoke" / "02_scroll_down.wav"
MAX_WAV_SECONDS = 8.0
FUSION_SECONDS = 0.25


class _CaptionDisabled:
    def set_test_window_caption(self, _target, _caption):
        return False


class _IdleSource:
    def read(self, _timeout):
        return FrameReadResult(FrameReadKind.TIMEOUT)

    def close(self):
        pass


class _PointSource:
    def __init__(self, frames):
        self.frames = list(frames)
        self.closed = False

    def read(self, _timeout):
        stamp, pose, wrist_y = self.frames.pop(0)
        return FrameReadResult(FrameReadKind.FRAME, CapturedFrame(stamp, (pose, wrist_y)))

    def close(self):
        self.closed = True


class _PointProvider:
    def detect(self, frame, _captured_at):
        pose, wrist_y = frame
        points = [Landmark(0.5, 0.5) for _ in range(21)]
        points[0] = Landmark(0.5, wrist_y)
        extended = {"neutral": {8, 12, 16, 20}, "point": {8}}[pose]
        for pip, tip, x in ((6, 8, 0.45), (10, 12, 0.53), (14, 16, 0.61), (18, 20, 0.69)):
            points[pip] = Landmark(x, wrist_y - 0.20)
            points[tip] = Landmark(x, wrist_y - (0.44 if tip in extended else 0.05))
        points[4] = Landmark(0.93, wrist_y - 0.12)
        return [tuple(points)]

    def close(self):
        pass


class _GestureBridge:
    def __init__(self, controller):
        self._controller = controller
        self.events = []

    def emit(self, intent: GestureIntent):
        result = self._controller.submit_gesture(intent)
        self.events.append({
            "kind": intent.kind.value,
            "x": intent.x,
            "y": intent.y,
            "controller_result": result.kind,
        })


def _process_memory_bytes():
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    class _Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = _Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        return None
    return {
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
    }


def _vosk_version(site_packages: Path) -> str | None:
    for distribution in distributions(path=[str(site_packages)]):
        if (distribution.metadata.get("Name") or "").lower() == "vosk":
            return distribution.version
    return None


def _load_model():
    # Reuse the app's local-only import overlay and singleton Vosk model loader.
    from multimodal_assistant.desktop_app import (
        BASE_VENV_SITE,
        VOSK_MODEL,
        _enable_local_vosk_overlay,
        _load_local_vosk_model,
    )

    _enable_local_vosk_overlay()
    vosk, model = _load_local_vosk_model()
    return vosk, model, VOSK_MODEL, BASE_VENV_SITE


def _read_wav(controller, recognizer, sample_rate_hz: int):
    source = WavAudioSource(WAV_PATH, max_duration_seconds=MAX_WAV_SECONDS)
    decoder = VoskUtteranceDecoder(
        recognizer, controller, sample_rate_hz=sample_rate_hz,
        max_duration_seconds=MAX_WAV_SECONDS,
    )
    source.start()
    started_at = time.monotonic()
    cpu_before = time.process_time()
    audio_frames = 0
    try:
        while True:
            item = source.read(0)
            if item.kind == AudioReadKind.END_OF_STREAM:
                break
            if item.kind != AudioReadKind.FRAME or item.chunk is None:
                raise RuntimeError(f"WAV source failed: {item.reason}")
            chunk = item.chunk
            decoder.feed(
                chunk.pcm16,
                sample_rate_hz=chunk.sample_rate_hz,
                captured_at=chunk.captured_at,
            )
            audio_frames += len(chunk.pcm16) // 2
            due = started_at + audio_frames / sample_rate_hz
            remaining = due - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
    finally:
        if not source.close():
            raise RuntimeError("WAV source close failed")
    outcome = decoder.finish()
    return outcome, time.monotonic() - started_at, time.process_time() - cpu_before


def main() -> int:
    if not WAV_PATH.is_file():
        raise FileNotFoundError(WAV_PATH)
    import wave

    with wave.open(str(WAV_PATH), "rb") as wav:
        wav_info = {
            "channels": wav.getnchannels(),
            "sample_width_bytes": wav.getsampwidth(),
            "sample_rate_hz": wav.getframerate(),
            "frames": wav.getnframes(),
            "duration_seconds": wav.getnframes() / wav.getframerate(),
            "compression": wav.getcomptype(),
        }
    if (
        wav_info["channels"] != 1
        or wav_info["sample_width_bytes"] != 2
        or wav_info["compression"] != "NONE"
        or wav_info["duration_seconds"] > MAX_WAV_SECONDS
    ):
        raise ValueError("expected short, uncompressed mono PCM16 WAV")

    memory_before = _process_memory_bytes()
    cpu_before = time.process_time()
    load_started = time.monotonic()
    vosk, model, model_path, base_site = _load_model()
    vosk.SetLogLevel(-1)
    model_load_seconds = time.monotonic() - load_started
    model_load_cpu_seconds = time.process_time() - cpu_before
    memory_after_load = _process_memory_bytes()

    target = TargetLease(f"hybrid-wav-{os.getpid()}", os.getpid(), 1)
    surface = AppOwnedScrollSurface(target, initial_position=50)
    router = CommandRouter(
        target, _CaptionDisabled(), scroll_surface=surface, dry_run=False,
    )
    idle_pipeline = GestureFramePipeline(
        source_factory=_IdleSource,
        landmark_provider_factory=_PointProvider,
        interpreter=GestureInterpreter(DiagnosticIntentSink(), clock=time.monotonic),
        diagnostic_sink=DiagnosticIntentSink(),
    )
    controller = ApplicationController(
        target,
        router,
        surface,
        idle_pipeline,
        fusion_window_seconds=FUSION_SECONDS,
        target_selector=lambda x, y: (
            target.target_id if 0.25 <= x <= 0.75 and 0.25 <= y <= 0.75 else None
        ),
    )
    controller.set_hybrid_targeting(True)

    no_target_before = surface.read_position(target)
    no_target_started = time.monotonic()
    no_target_outcome, no_target_elapsed, no_target_cpu = _read_wav(
        controller, vosk.KaldiRecognizer(model, wav_info["sample_rate_hz"]),
        wav_info["sample_rate_hz"],
    )
    no_target_dispatch = no_target_outcome.dispatch_result
    no_target_tick = controller.tick()
    no_target_after = surface.read_position(target)

    base = time.monotonic() - 0.16
    point_frames = [
        (base, "neutral", 0.95),
        (base + 0.05, "point", 0.99),
        (base + 0.10, "point", 0.99),
    ]
    point_source = _PointSource(point_frames)
    selection_pipeline = GestureFramePipeline(
        source_factory=lambda: point_source,
        landmark_provider_factory=_PointProvider,
        interpreter=GestureInterpreter(_GestureBridge(controller), clock=time.monotonic),
        diagnostic_sink=DiagnosticIntentSink(),
    )
    gesture_bridge = selection_pipeline._interpreter._sink
    controller.set_gesture_mode("scroll")
    controller.set_hybrid_targeting(True)
    selection_pipeline.resume()
    point_statuses = [selection_pipeline.process_next() for _ in point_frames]
    target_selected = controller.selected_target_id
    selection_pipeline.close()
    selected_at = time.monotonic()

    valid_before = surface.read_position(target)
    valid_outcome, valid_elapsed, valid_cpu = _read_wav(
        controller, vosk.KaldiRecognizer(model, wav_info["sample_rate_hz"]),
        wav_info["sample_rate_hz"],
    )
    valid_dispatched_at = time.monotonic()
    valid_dispatch = valid_outcome.dispatch_result
    target_age_at_dispatch = valid_dispatched_at - selected_at
    valid_execution = []
    if getattr(valid_dispatch, "kind", None) == "staged":
        # Ensure the production fusion delay has actually elapsed.
        time.sleep(max(0.0, FUSION_SECONDS + 0.005))
        valid_execution = controller.tick()
    valid_after = surface.read_position(target)
    memory_after = _process_memory_bytes()

    result_status = valid_execution[0].status.value if valid_execution else None
    report = {
        "scope": "local WAV only; no device, no playback, no visible UI",
        "python": sys.version.split()[0],
        "vosk_version": _vosk_version(base_site),
        "model_directory": model_path.name,
        "model_load_seconds": model_load_seconds,
        "model_load_cpu_seconds": model_load_cpu_seconds,
        "wav": {
            **wav_info,
            "name": WAV_PATH.name,
            "sha256": hashlib.sha256(WAV_PATH.read_bytes()).hexdigest(),
        },
        "no_target_case": {
            "expected_for_comparison_only": "انزل تحت",
            "raw_vosk_transcript": no_target_outcome.transcript,
            "rejection": no_target_outcome.rejection_reason,
            "dispatch_kind": getattr(no_target_dispatch, "kind", None),
            "decode_and_stream_seconds": no_target_elapsed,
            "decode_cpu_seconds": no_target_cpu,
            "surface_position": [no_target_before, no_target_after],
            "surface_changed": no_target_before != no_target_after,
            "pending_router_results": len(no_target_tick),
        },
        "target_case": {
            "synthetic_pipeline_statuses": [status.value for status in point_statuses],
            "point_gesture_events": gesture_bridge.events,
            "gesture_source_closed": point_source.closed,
            "selected_target_matches_app_lease": target_selected == target.target_id,
            "target_age_at_audio_dispatch_seconds": target_age_at_dispatch,
            "raw_vosk_transcript": valid_outcome.transcript,
            "rejection": valid_outcome.rejection_reason,
            "dispatch_kind": getattr(valid_dispatch, "kind", None),
            "decode_and_stream_seconds": valid_elapsed,
            "decode_cpu_seconds": valid_cpu,
            "surface_position": [valid_before, valid_after],
            "execution_status": result_status,
            "execution_reason": valid_execution[0].reason if valid_execution else None,
            "observed_state": valid_execution[0].observed_state if valid_execution else None,
            "target_ttl_seconds": 2.0,
            "fusion_window_seconds": FUSION_SECONDS,
        },
        "process_working_set_bytes": {
            "before_model": memory_before["working_set_bytes"] if memory_before else None,
            "after_model_load": memory_after_load["working_set_bytes"] if memory_after_load else None,
            "after_cases": memory_after["working_set_bytes"] if memory_after else None,
            "observed_peak": memory_after["peak_working_set_bytes"] if memory_after else None,
            "sampling_boundary": "this diagnostic process only",
        },
        "devices_opened": False,
        "audio_played": False,
        "os_input_sent": False,
    }
    controller.stop()
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))

    no_target_safe = (
        no_target_before == no_target_after
        and getattr(no_target_dispatch, "kind", None) == "rejected"
        and not no_target_tick
    )
    target_executed = (
        target_selected == target.target_id
        and valid_outcome.transcript == "انزل تحت"
        and result_status == "succeeded"
        and valid_after != valid_before
    )
    return 0 if no_target_safe and target_executed else 1


if __name__ == "__main__":
    raise SystemExit(main())
