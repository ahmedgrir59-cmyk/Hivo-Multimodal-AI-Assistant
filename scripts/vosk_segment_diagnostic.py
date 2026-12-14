"""Compare legacy EOF-only Vosk decode with completed-segment collection."""

import argparse
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time
import wave
from typing import Protocol, Sequence

from multimodal_assistant.contracts import CommandStatus, TargetLease
from multimodal_assistant.gesture_pipeline import (
    DiagnosticIntentSink,
    FrameReadKind,
    FrameReadResult,
    GestureFramePipeline,
)
from multimodal_assistant.gestures import GestureInterpreter
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.scroll_surface import AppOwnedScrollSurface
from multimodal_assistant.text_command_parser import EgyptianTextCommandParser
from multimodal_assistant.text_command_router import TextCommandRouter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = PROJECT_ROOT / "testdata" / "vosk-hoda-smoke"
MODEL_DIR = PROJECT_ROOT / "models-g0" / "vosk-model-ar-mgb2-0.4"
SAMPLE_RATE_HZ = 22_050
CHUNK_FRAMES = 4_000
STOP_REPETITIONS = 3
FIXED_CASES = (
    ("scroll_up", "اطلع فوق", "01_scroll_up.wav"),
    ("scroll_down", "انزل تحت", "02_scroll_down.wav"),
    ("emergency_stop", "وقّف", "03_emergency_stop.wav"),
    ("negated_scroll", "ما تطلعش فوق", "04_negated_scroll.wav"),
)


class TextDispatcher(Protocol):
    def dispatch(self, text: object, *, timestamp: float) -> object: ...


@dataclass(frozen=True)
class DispatchOutcome:
    transcript: str | None
    rejection_reason: str | None
    dispatch_result: object | None


def _text_part(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Vosk result text must be a string")
    return value.strip()


def assemble_vosk_transcript(
    completed_segments: Sequence[str], eof_text: str
) -> tuple[str | None, str | None]:
    """Keep at most one completed segment; reject multi-segment ambiguity."""
    if len(completed_segments) > 1:
        return None, "multiple-completed-segments"
    tail = _text_part(eof_text)
    if not completed_segments:
        if not tail:
            return None, "empty-transcript"
        return tail, None

    segment = _text_part(completed_segments[0])
    if not segment:
        return None, "empty-completed-segment"
    transcript = " ".join(part for part in (segment, tail) if part)
    return transcript, None


def dispatch_vosk_results(
    completed_segments: Sequence[str],
    eof_text: str,
    dispatcher: TextDispatcher,
    *,
    timestamp: float,
) -> DispatchOutcome:
    """Dispatch one assembled full transcript, or fail closed before dispatch."""
    transcript, rejection_reason = assemble_vosk_transcript(completed_segments, eof_text)
    if transcript is None:
        return DispatchOutcome(None, rejection_reason, None)
    result = dispatcher.dispatch(transcript, timestamp=timestamp)
    return DispatchOutcome(transcript, None, result)


class _NoOpCaptionAdapter:
    def set_test_window_caption(self, _target, _caption):
        return True


class _IdleFrameSource:
    def read(self, _timeout_seconds):
        return FrameReadResult(FrameReadKind.TIMEOUT)

    def close(self):
        pass


class _NoLandmarkProvider:
    def detect(self, _frame):
        return None

    def close(self):
        pass


def _read_wav(path: Path) -> tuple[bytes, dict[str, object], str]:
    if not path.is_file():
        raise FileNotFoundError(f"synthetic test fixture missing: {path.name}")
    with wave.open(str(path), "rb") as wav:
        metadata = {
            "channels": wav.getnchannels(),
            "sample_width_bytes": wav.getsampwidth(),
            "sample_rate_hz": wav.getframerate(),
            "frames": wav.getnframes(),
            "duration_seconds": wav.getnframes() / wav.getframerate(),
            "compression": wav.getcomptype(),
        }
        if (
            metadata["channels"] != 1
            or metadata["sample_width_bytes"] != 2
            or metadata["sample_rate_hz"] != SAMPLE_RATE_HZ
            or metadata["compression"] != "NONE"
        ):
            raise ValueError(f"expected mono PCM16/22050Hz fixture: {path.name}")
        pcm = wav.readframes(wav.getnframes())
    return pcm, metadata, hashlib.sha256(path.read_bytes()).hexdigest()


def _new_route_session():
    target = TargetLease(f"vosk-segment-{time.monotonic_ns()}", os.getpid(), 1)
    surface = AppOwnedScrollSurface(target, initial_position=50)
    router = CommandRouter(target, _NoOpCaptionAdapter(), scroll_surface=surface, dry_run=False)
    pipeline = GestureFramePipeline(
        source_factory=_IdleFrameSource,
        landmark_provider_factory=_NoLandmarkProvider,
        interpreter=GestureInterpreter(DiagnosticIntentSink(), clock=time.monotonic),
        diagnostic_sink=DiagnosticIntentSink(),
    )
    dispatcher = TextCommandRouter(EgyptianTextCommandParser(), router, target, pipeline)
    pipeline.resume()
    return target, surface, router, pipeline, dispatcher


def _route_transcript(raw_text: str) -> dict[str, object]:
    target, surface, router, pipeline, dispatcher = _new_route_session()
    before = surface.read_position(target)
    try:
        dispatched = dispatcher.dispatch(raw_text, timestamp=time.monotonic())
        execution = None
        if dispatched.command_result and dispatched.command_result.status == CommandStatus.QUEUED:
            pending = router.process_pending()
            execution = pending[0] if pending else None
        after = surface.read_position(target)
        return {
            "parsed_intent": dispatched.event.intent if dispatched.event else None,
            "submit_status": dispatched.command_result.status.value if dispatched.command_result else None,
            "execution_status": execution.status.value if execution else None,
            "execution_reason": execution.reason if execution else None,
            "observed_state": execution.observed_state if execution else None,
            "stop_requested": dispatched.stop_requested,
            "pipeline_paused": dispatched.pipeline_paused,
            "surface_before": before,
            "surface_after": after,
            "surface_changed": before != after,
        }
    finally:
        router.emergency_disable()
        pipeline.close()


def _decode(model, pcm: bytes, mode: str) -> dict[str, object]:
    from vosk import KaldiRecognizer

    recognizer = KaldiRecognizer(model, SAMPLE_RATE_HZ)
    total_frames = 0
    chunk_index = 0
    completed_segments: list[str] = []
    events: list[dict[str, object]] = []
    started_at = time.perf_counter()
    bytes_per_frame = 2
    chunk_bytes = CHUNK_FRAMES * bytes_per_frame

    for offset in range(0, len(pcm), chunk_bytes):
        chunk = pcm[offset:offset + chunk_bytes]
        chunk_frames = len(chunk) // bytes_per_frame
        total_frames += chunk_frames
        chunk_index += 1
        endpoint = bool(recognizer.AcceptWaveform(chunk))
        if endpoint:
            event: dict[str, object] = {
                "kind": "completed-segment",
                "chunk_index": chunk_index,
                "frame_end": total_frames,
                "time_end_seconds": total_frames / SAMPLE_RATE_HZ,
            }
            if mode == "segment-aware":
                segment = str(json.loads(recognizer.Result()).get("text", ""))
                completed_segments.append(segment)
                event["result_text"] = segment
            else:
                event["result_text"] = None
                event["result_discarded_by_legacy_path"] = True
            events.append(event)

    eof_text = str(json.loads(recognizer.FinalResult()).get("text", ""))
    events.append({
        "kind": "eof-final-result",
        "frame_end": total_frames,
        "time_end_seconds": total_frames / SAMPLE_RATE_HZ,
        "result_text": eof_text,
    })
    inference_seconds = time.perf_counter() - started_at

    if mode == "legacy-final-only":
        transcript = eof_text.strip()
        route = _route_transcript(transcript)
        decision = {
            "transcript": transcript,
            "rejection_reason": None,
            "dispatch_attempted": True,
            "route": route,
        }
    elif mode == "segment-aware":
        target, surface, router, pipeline, dispatcher = _new_route_session()
        before = surface.read_position(target)
        try:
            assembled = dispatch_vosk_results(
                completed_segments,
                eof_text,
                dispatcher,
                timestamp=time.monotonic(),
            )
            route = None
            if assembled.dispatch_result is not None:
                dispatched = assembled.dispatch_result
                execution = None
                if dispatched.command_result and dispatched.command_result.status == CommandStatus.QUEUED:
                    pending = router.process_pending()
                    execution = pending[0] if pending else None
                after = surface.read_position(target)
                route = {
                    "parsed_intent": dispatched.event.intent if dispatched.event else None,
                    "submit_status": dispatched.command_result.status.value if dispatched.command_result else None,
                    "execution_status": execution.status.value if execution else None,
                    "execution_reason": execution.reason if execution else None,
                    "observed_state": execution.observed_state if execution else None,
                    "stop_requested": dispatched.stop_requested,
                    "pipeline_paused": dispatched.pipeline_paused,
                    "surface_before": before,
                    "surface_after": after,
                    "surface_changed": before != after,
                }
            else:
                after = surface.read_position(target)
            decision = {
                "transcript": assembled.transcript,
                "rejection_reason": assembled.rejection_reason,
                "dispatch_attempted": assembled.dispatch_result is not None,
                "route": route,
                "completed_segment_count": len(completed_segments),
                "eof_text": eof_text,
            }
        finally:
            router.emergency_disable()
            pipeline.close()
    else:
        raise ValueError(f"unknown decode mode: {mode}")

    return {
        "mode": mode,
        "endpoint_events_in_order": events,
        "inference_seconds": inference_seconds,
        "recognition_grammar_used": False,
        "partial_results_used": False,
        "decision": decision,
    }


def _case_plan():
    planned = [FIXED_CASES[0], FIXED_CASES[1]]
    stop = FIXED_CASES[2]
    planned.extend(
        (f"emergency_stop_repeat_{index}", stop[1], stop[2])
        for index in range(1, STOP_REPETITIONS + 1)
    )
    planned.append(FIXED_CASES[3])
    planned.append(("digital_silence", "<no speech>", None))
    return planned


def run() -> dict[str, object]:
    from vosk import Model, SetLogLevel

    SetLogLevel(-1)
    load_started_at = time.perf_counter()
    model = Model(str(MODEL_DIR))
    model_load_seconds = time.perf_counter() - load_started_at
    rows = []
    silence_pcm = bytes(SAMPLE_RATE_HZ * 2)

    for label, expected_text, file_name in _case_plan():
        if file_name is None:
            pcm = silence_pcm
            source_sha256 = None
            wav_metadata = {
                "channels": 1,
                "sample_width_bytes": 2,
                "sample_rate_hz": SAMPLE_RATE_HZ,
                "frames": SAMPLE_RATE_HZ,
                "duration_seconds": 1.0,
                "compression": "NONE",
                "generated_in_memory": True,
            }
        else:
            pcm, wav_metadata, source_sha256 = _read_wav(FIXTURE_DIR / file_name)

        variants = []
        for mode in ("legacy-final-only", "segment-aware"):
            variants.append(_decode(model, pcm, mode))
        rows.append({
            "label": label,
            "expected_text_for_comparison_only": expected_text,
            "wav_name": file_name,
            "source_sha256": source_sha256,
            "audio": wav_metadata,
            "variants_in_fixed_order": variants,
        })

    return {
        "vosk_version": version("vosk"),
        "model_directory_name": MODEL_DIR.name,
        "model_load_seconds": model_load_seconds,
        "input_order": [row["label"] for row in rows],
        "stop_repetitions": STOP_REPETITIONS,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "chunk_frames": CHUNK_FRAMES,
        "models_and_wavs_modified": False,
        "partial_results_used_for_execution": False,
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=FIXTURE_DIR / "segment-diagnostic.json",
        help="new UTF-8 JSON report; existing file is never replaced",
    )
    args = parser.parse_args()
    report = run()
    serialized = json.dumps(report, ensure_ascii=True, sort_keys=True)
    with args.report.open("x", encoding="utf-8", newline="\n") as output:
        output.write(serialized + "\n")
    print(json.dumps({
        "report": str(args.report),
        "case_runs": len(report["cases"]),
        "stop_repetitions": report["stop_repetitions"],
        "model_load_seconds": report["model_load_seconds"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
