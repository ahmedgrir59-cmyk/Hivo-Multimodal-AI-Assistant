"""Offline synthetic WAV smoke through the application controller and router.

Uses one fixed project Hoda fixture; it opens no media device, writes no audio,
and records no output file. This checks the internal application surface only,
not the Tk widget or live microphone accuracy.
"""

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
from multimodal_assistant.desktop_app import PROJECT_ROOT, _load_local_vosk_model
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.scroll_surface import AppOwnedScrollSurface


class _IdlePipeline:
    def pause(self):
        return True


class _CaptionDisabled:
    def set_test_window_caption(self, _target, _caption):
        return False


def _working_set_bytes() -> int | None:
    if os.name != "nt":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    if not psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.WorkingSetSize)


def main() -> int:
    path = PROJECT_ROOT / "testdata" / "vosk-hoda-smoke" / "02_scroll_down.wav"
    if not path.is_file():
        raise FileNotFoundError("fixed project WAV fixture is missing")
    before_ws = _working_set_bytes()
    load_cpu_start = time.process_time()
    load_start = time.perf_counter()
    vosk, model = _load_local_vosk_model()
    load_seconds = time.perf_counter() - load_start
    load_cpu_seconds = time.process_time() - load_cpu_start
    after_load_ws = _working_set_bytes()

    target = TargetLease(f"app-wav-smoke-{os.getpid()}", os.getpid(), 1)
    surface = AppOwnedScrollSurface(target, initial_position=50)
    router = CommandRouter(
        target, _CaptionDisabled(), scroll_surface=surface, dry_run=False,
        clock=time.monotonic,
    )
    controller = ApplicationController(target, router, surface, _IdlePipeline())
    recognizer = vosk.KaldiRecognizer(model, 22_050)
    decoder = VoskUtteranceDecoder(recognizer, controller, sample_rate_hz=22_050)
    source = WavAudioSource(path, max_duration_seconds=30.0)
    source.start()
    decode_start = time.perf_counter()
    decode_cpu_start = time.process_time()
    while True:
        read = source.read(0.0)
        if read.kind == AudioReadKind.END_OF_STREAM:
            break
        if read.kind != AudioReadKind.FRAME or read.chunk is None:
            raise RuntimeError(f"WAV source failed: {read.reason}")
        decoder.feed(
            read.chunk.pcm16,
            sample_rate_hz=read.chunk.sample_rate_hz,
            captured_at=read.chunk.captured_at,
        )
    outcome = decoder.finish()
    decode_seconds = time.perf_counter() - decode_start
    decode_cpu_seconds = time.process_time() - decode_cpu_start
    source.close()
    before = surface.read_position(target)
    time.sleep(0.27)  # let the same fusion window as the app elapse
    results = controller.tick()
    after = surface.read_position(target)
    after_run_ws = _working_set_bytes()

    report = {
        "fixture": path.name,
        "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model_load_seconds": round(load_seconds, 6),
        "model_load_cpu_seconds": round(load_cpu_seconds, 6),
        "decode_seconds": round(decode_seconds, 6),
        "decode_cpu_seconds": round(decode_cpu_seconds, 6),
        "working_set_before_bytes": before_ws,
        "working_set_after_model_load_bytes": after_load_ws,
        "working_set_after_route_bytes": after_run_ws,
        "raw_transcript": outcome.transcript,
        "rejection_reason": outcome.rejection_reason,
        "route_kind": getattr(outcome.dispatch_result, "kind", None),
        "command_statuses": [result.status.value for result in results],
        "surface_before": before,
        "surface_after": after,
        "scope": "synthetic local WAV to in-process AppOwnedScrollSurface; not Tk or microphone evidence",
    }
    print(json.dumps(report, ensure_ascii=True, separators=(",", ":")))
    return 0 if outcome.transcript == "انزل تحت" and after == 52 else 1


if __name__ == "__main__":
    raise SystemExit(main())
