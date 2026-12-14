"""Offline WAV -> Vosk -> exact parser -> internal scroll test surface smoke."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import time
import wave

from vosk import KaldiRecognizer, Model, SetLogLevel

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
DEFAULT_MODEL = PROJECT_ROOT / "models-g0" / "vosk-model-ar-mgb2-0.4"
MAX_WAV_SECONDS = 15.0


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


def _parse_case(value: str) -> tuple[str, str, Path]:
    parts = value.split("|", 2)
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError("case must be LABEL|EXPECTED_TEXT|WAV_PATH")
    return parts[0], parts[1], Path(parts[2]).expanduser()


def _recognize(model: Model, wav_path: Path) -> tuple[str, dict[str, object], float]:
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV fixture not found: {wav_path}")
    with wave.open(str(wav_path), "rb") as wav:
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
            or metadata["sample_rate_hz"] <= 0
            or metadata["compression"] != "NONE"
            or metadata["duration_seconds"] > MAX_WAV_SECONDS
        ):
            raise ValueError(f"WAV must be short mono PCM16: {wav_path.name}")

        recognizer = KaldiRecognizer(model, metadata["sample_rate_hz"])
        started_at = time.perf_counter()
        while True:
            pcm = wav.readframes(4000)
            if not pcm:
                break
            recognizer.AcceptWaveform(pcm)
        raw_result = json.loads(recognizer.FinalResult())
        elapsed_seconds = time.perf_counter() - started_at
    return str(raw_result.get("text", "")), metadata, elapsed_seconds


def _new_dispatch_path():
    target = TargetLease("vosk-text-smoke-surface", os.getpid(), 1)
    surface = AppOwnedScrollSurface(target, initial_position=50)
    router = CommandRouter(
        target,
        _NoOpCaptionAdapter(),
        scroll_surface=surface,
        dry_run=False,
    )
    pipeline = GestureFramePipeline(
        source_factory=_IdleFrameSource,
        landmark_provider_factory=_NoLandmarkProvider,
        interpreter=GestureInterpreter(DiagnosticIntentSink(), clock=time.monotonic),
        diagnostic_sink=DiagnosticIntentSink(),
    )
    pipeline.resume()
    dispatcher = TextCommandRouter(
        EgyptianTextCommandParser(), router, target, pipeline
    )
    return target, surface, router, pipeline, dispatcher


def run(model_path: Path, cases: list[tuple[str, str, Path]]) -> dict[str, object]:
    if not model_path.is_dir():
        raise FileNotFoundError(f"local Vosk model directory missing: {model_path}")
    SetLogLevel(-1)
    load_started_at = time.perf_counter()
    model = Model(str(model_path))
    model_load_seconds = time.perf_counter() - load_started_at

    target, surface, router, pipeline, dispatcher = _new_dispatch_path()
    output_cases: list[dict[str, object]] = []
    try:
        for label, expected_text, wav_path in cases:
            raw_text, wav_metadata, inference_seconds = _recognize(model, wav_path)
            before = surface.read_position(target)
            dispatched = dispatcher.dispatch(raw_text, timestamp=time.monotonic())

            execution = None
            if (
                dispatched.command_result is not None
                and dispatched.command_result.status == CommandStatus.QUEUED
            ):
                processed = router.process_pending()
                execution = processed[0] if processed else None

            after = surface.read_position(target)
            output_cases.append({
                "label": label,
                "expected_text_for_comparison_only": expected_text,
                "wav_name": wav_path.name,
                "wav": wav_metadata,
                "vosk_raw_text": raw_text,
                "recognition_grammar_used": False,
                "inference_seconds": inference_seconds,
                "parsed_intent": dispatched.event.intent if dispatched.event else None,
                "submit_status": (
                    dispatched.command_result.status.value
                    if dispatched.command_result else None
                ),
                "execution_status": execution.status.value if execution else None,
                "execution_reason": execution.reason if execution else None,
                "observed_state": execution.observed_state if execution else None,
                "stop_requested": dispatched.stop_requested,
                "pipeline_paused": dispatched.pipeline_paused,
                "surface_position_before": before,
                "surface_position_after": after,
                "surface_changed": before != after,
            })
    finally:
        router.emergency_disable()
        pipeline.close()

    return {
        "vosk_version": version("vosk"),
        "model_directory_name": model_path.name,
        "model_load_seconds": model_load_seconds,
        "cases": output_cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--case",
        type=_parse_case,
        action="append",
        required=True,
        metavar="LABEL|EXPECTED_TEXT|WAV_PATH",
        help="explicit short synthetic WAV fixture; may be repeated",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="optional new UTF-8 JSON report path; an existing file is never replaced",
    )
    args = parser.parse_args()
    result = run(args.model_dir, args.case)
    serialized = json.dumps(result, ensure_ascii=True, sort_keys=True)
    if args.report is not None:
        with args.report.open("x", encoding="utf-8", newline="\n") as report_file:
            report_file.write(serialized + "\n")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
