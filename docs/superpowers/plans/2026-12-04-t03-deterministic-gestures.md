# T03 Deterministic Gesture Interpreter Implementation Plan

**Goal:** Convert timestamped normalized hand landmarks into safe internal intents for pointer movement, left click, and scroll.

**Architecture:** A pure deterministic interpreter consumes 21 MediaPipe-style x/y landmarks, uses injected monotonic time and configurable thresholds, and sends internal intents to a recording sink. It never imports or invokes an OS input adapter. It starts inactive and requires an open-hand neutral pose after activation, pause, invalid input, or tracking loss before gestures can arm.

**Tech Stack:** Python 3.11, standard library only, `unittest`.

**Spec:** `00_MASTER.md` sections 4–5 and Dot's T03 delegation (timestamped landmarks; move/click/scroll intents only; safe reset, pause, loss, freshness, and re-arm behavior).

## Global Constraints

- No camera/microphone, network, dependency installation, UI, OS input, Hivo, or mobile integration.
- Output only internal intents; the sink records events and has no platform capability.
- Inactive by default; pause requires explicit `activate()` and a neutral open-hand sample.
- Invalid, stale, out-of-order, or missing tracking clears transient gesture state and requires neutral re-arming.
- A configurable maximum inter-frame gap is independent of sample age; the first resumed frame after a silent gap is discarded and requires neutral re-arming.
- Once a scroll posture is entered, transitional pinch is suppressed until a valid neutral pose clears the scroll context.
- Synthetic fixtures establish deterministic state-machine behavior only; they do not establish live camera accuracy or latency.
- Keep T02 contracts unchanged and run the native T02 integration test as regression.
- Prepare a synchronous, fixture-driven `FrameSource -> LandmarkProvider -> GestureInterpreter -> DiagnosticIntentSink` path; do not add camera access, a model, queue, UI, or OS dispatch.
- Source owns a monotonic capture timestamp and receives a read timeout argument. EOF and terminal source/inference errors release source/provider; pause clears diagnostic output and requires explicit resume. Do not claim timeout can interrupt a real backend until tested.

## Review Focus

- Pinch jitter near the close threshold must produce at most one click until release crosses the wider hysteresis boundary.
- Reacquiring a hand already pinching after loss/pause must not click; open-hand neutral followed by a new pinch must re-arm.
- A silent gap without explicit tracking loss must also drop the first resumed pinch/scroll frame and discard the old scroll anchor.
- Two-finger scroll must not be interpreted as pointer movement or click; a held scroll pose emits no repeated ticks.
- A transient pinch while leaving scroll posture must not click before a neutral pose.
- NaN/out-of-range landmarks, non-monotonic timestamps, and stale samples must not leak intents or retain transitional state.
- A sink receives immutable internal intents only; no OS adapter is reachable from the interpreter.
- The frame pipeline preserves capture timestamp, handles timeout/EOF/errors/no-hand/multi-hand/invalid landmarks at one `process_next()` entry, clears diagnostics on pause, and closes both resources on pause/terminal failure/context exit.

## Task 1: Deterministic state machine with sequence tests

**Files:**

- Create `src/multimodal_assistant/gestures.py`.
- Create `tests/test_gestures.py`.
- Modify `02_STATUS.md`, `03_HANDOFF.md`, and `04_DECISIONS.md` after verification.

**Interfaces:**

- `Landmark(x: float, y: float)`, `LandmarkSample(timestamp: float, landmarks: tuple[Landmark, ...] | None, tracking_ok: bool=True)`.
- `GestureIntent(kind, timestamp, x=None, y=None, direction=None)` with kinds `move_cursor`, `left_click`, and `scroll`.
- `GestureInterpreter(sink, *, clock, thresholds)` exposes `activate()`, `pause()`, and `process(sample)`.

- [x] Add fixed 21-point pose fixtures and recording-only sink; first test inactive suppression and the move/click/scroll happy paths.
- [x] Run those tests RED before implementation.
- [x] Implement input validation, explicit activation/neutral arming, movement smoothing, pinch hysteresis/release-to-rearm, and one-shot scroll direction detection.
- [x] Add sequence tests for jitter/no-repeat, idle, tracking loss and pinch reacquisition, pause/reactivation, invalid/stale/future/out-of-order samples, both scroll directions, and intentional re-arm.
- [x] Run `python -m unittest discover -s tests -v` with native T02 opt-in enabled; 17 T02 tests plus 17 T03 tests passed (34 total); the silent-gap and scroll-to-pinch RED regressions passed after the fix.
- [x] Add injectable synchronous frame-source and landmark-provider seam with a diagnostic-only sink; exercise fixed input fixtures only.
- [x] Run `python -m unittest discover -s tests -p test_gesture_pipeline.py -v`; 8 tests passed (timeout, EOF/errors, hand cardinality/validity, capture timestamp, pause/resume and resource cleanup).
- [x] Re-run full suite with native T02 enabled; 17 T02 tests plus 25 T03 tests passed (42 total), no skips; `compileall` exit 0.
- [x] Run `python -m compileall -q src tests` and record exact output, limitations, and review handoff.
