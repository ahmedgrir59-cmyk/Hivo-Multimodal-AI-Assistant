"""One-shot original-rate vs 16 kHz diagnostic for local synthetic WAVs."""

import argparse
import audioop
import hashlib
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
FIXTURE_DIR = PROJECT_ROOT / "testdata" / "vosk-hoda-smoke"
MODEL_DIR = PROJECT_ROOT / "models-g0" / "vosk-model-ar-mgb2-0.4"
SILENCE_RATE_HZ = 22_050
SILENCE_DURATION_SECONDS = 1.0

FIXTURES = (
    ("scroll_up", "اطلع فوق", "01_scroll_up.wav"),
    ("scroll_down", "انزل تحت", "02_scroll_down.wav"),
    ("emergency_stop", "وقّف", "03_emergency_stop.wav"),
    ("negated_scroll", "ما تطلعش فوق", "04_negated_scroll.wav"),
)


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


def _read_fixture(path: Path) -> tuple[bytes, dict[str, object], str]:
    if not path.is_file():
        raise FileNotFoundError(f"missing explicit synthetic fixture: {path.name}")
    with wave.open(str(path), "rb") as wav:
        metadata: dict[str, object] = {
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
            or metadata["sample_rate_hz"] != 22_050
            or metadata["compression"] != "NONE"
        ):
            raise ValueError(f"expected mono PCM16/22050Hz fixture: {path.name}")
        pcm = wav.readframes(wav.getnframes())
    return pcm, metadata, hashlib.sha256(path.read_bytes()).hexdigest()


def _sample_metrics(pcm: bytes, sample_rate_hz: int) -> dict[str, object]:
    frames = len(pcm) // 2
    rms = audioop.rms(pcm, 2)
    return {
        "sample_rate_hz": sample_rate_hz,
        "frames": frames,
        "duration_seconds": frames / sample_rate_hz,
        "rms_pcm16": rms,
        "rms_full_scale": rms / 32768.0,
        "sample_width_bytes": 2,
        "channels": 1,
    }


def _transcribe(model: Model, pcm: bytes, sample_rate_hz: int) -> tuple[str, float]:
    recognizer = KaldiRecognizer(model, sample_rate_hz)
    started_at = time.perf_counter()
    for offset in range(0, len(pcm), 8_000):
        chunk = pcm[offset:offset + 8_000]
        if chunk:
            recognizer.AcceptWaveform(chunk)
    result = json.loads(recognizer.FinalResult())
    return str(result.get("text", "")), time.perf_counter() - started_at


def _route_in_isolated_session(raw_text: str) -> dict[str, object]:
    target = TargetLease(f"resample-{time.monotonic_ns()}", os.getpid(), 1)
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
    before = surface.read_position(target)
    try:
        dispatch = dispatcher.dispatch(raw_text, timestamp=time.monotonic())
        execution = None
        if dispatch.command_result and dispatch.command_result.status == CommandStatus.QUEUED:
            processed = router.process_pending()
            execution = processed[0] if processed else None
        after = surface.read_position(target)
        return {
            "parsed_intent": dispatch.event.intent if dispatch.event else None,
            "submit_status": dispatch.command_result.status.value if dispatch.command_result else None,
            "execution_status": execution.status.value if execution else None,
            "execution_reason": execution.reason if execution else None,
            "observed_state": execution.observed_state if execution else None,
            "stop_requested": dispatch.stop_requested,
            "pipeline_paused_by_stop": dispatch.pipeline_paused,
            "surface_before": before,
            "surface_after": after,
            "surface_changed": before != after,
        }
    finally:
        router.emergency_disable()
        pipeline.close()


def _run_variant(model: Model, pcm: bytes, rate: int) -> dict[str, object]:
    raw_text, inference_seconds = _transcribe(model, pcm, rate)
    return {
        "audio": _sample_metrics(pcm, rate),
        "inference_seconds": inference_seconds,
        "vosk_raw_text": raw_text,
        "recognition_grammar_used": False,
        "action_path": _route_in_isolated_session(raw_text),
    }


def run() -> dict[str, object]:
    SetLogLevel(-1)
    model_started_at = time.perf_counter()
    model = Model(str(MODEL_DIR))
    model_load_seconds = time.perf_counter() - model_started_at

    cases: list[dict[str, object]] = []
    inputs = []
    for label, expected_text, file_name in FIXTURES:
        source_pcm, source_metadata, source_hash = _read_fixture(FIXTURE_DIR / file_name)
        inputs.append((label, expected_text, source_pcm, source_metadata, source_hash, False))

    silence_pcm = bytes(int(SILENCE_RATE_HZ * SILENCE_DURATION_SECONDS) * 2)
    silence_metadata = _sample_metrics(silence_pcm, SILENCE_RATE_HZ)
    inputs.append((
        "digital_silence",
        "<no speech>",
        silence_pcm,
        silence_metadata,
        None,
        True,
    ))

    for label, expected_text, source_pcm, source_metadata, source_hash, synthetic in inputs:
        converted_pcm, _state = audioop.ratecv(source_pcm, 2, 1, 22_050, 16_000, None)
        cases.append({
            "label": label,
            "expected_text_for_comparison_only": expected_text,
            "synthetic_control": synthetic,
            "source_sha256": source_hash,
            "source_metadata": source_metadata,
            "variants": {
                "original_22050_hz": _run_variant(model, source_pcm, 22_050),
                "resampled_16000_hz": _run_variant(model, converted_pcm, 16_000),
            },
        })

    return {
        "vosk_version": version("vosk"),
        "model_directory_name": MODEL_DIR.name,
        "model_load_seconds": model_load_seconds,
        "resampling": {
            "method": "Python 3.11 audioop.ratecv",
            "input": "mono PCM16 at 22050 Hz",
            "output": "mono PCM16 at 16000 Hz",
            "ratio": "320/441",
            "conversion_storage": "in-memory only; original WAVs unchanged",
        },
        "sessions": "fresh parser/router/surface/pipeline for each case and variant",
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=FIXTURE_DIR / "resample-comparison.json",
        help="new report path; exclusive-create, existing file is not replaced",
    )
    args = parser.parse_args()
    result = run()
    serialized = json.dumps(result, ensure_ascii=True, sort_keys=True)
    with args.report.open("x", encoding="utf-8", newline="\n") as report_file:
        report_file.write(serialized + "\n")
    print(json.dumps({
        "report_path": str(args.report),
        "case_count": len(result["cases"]),
        "variant_count": 2,
        "model_load_seconds": result["model_load_seconds"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
