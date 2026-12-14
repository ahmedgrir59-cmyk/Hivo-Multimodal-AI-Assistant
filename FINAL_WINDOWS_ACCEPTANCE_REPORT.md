# Final Windows Acceptance Report — V7

Date: 2026-12-05 (Asia/Riyadh)
Target: `<PROJECT_ROOT>`
Decision: **NO-GO for final release; proceed only with controlled acceptance.**

The current Windows source was tested in its existing `.venv-mediapipe` environment. No package, model, or cloud service was added or used. The code was not changed: the full suite passed, and the physical-device gaps below were not reproduced as software defects with enough evidence to justify a code fix.

## Checks run

| Check | Observed result | Disposition |
|---|---|---|
| Full Windows suite: `$env:PYTHONPATH='src'; .\.venv-mediapipe\Scripts\python.exe -B -m unittest discover -s tests -v` | 236 discovered; 235 passed; one opt-in native Win32 test skipped; exit 0 | Pass. The three Linux-environment failures recorded in the V7 audit were not reproduced on Windows. |
| `\.venv-mediapipe\Scripts\python.exe -B -m compileall -q src scripts tests` | Initial attempt was denied while writing `__pycache__` outside the workspace sandbox. Same command with the required write approval exited 0. | Pass after environment permission. |
| Native Win32 integration, run separately with `MM_ASSISTANT_RUN_NATIVE_WIN32_TESTS=1` | 1 test passed. Hidden same-process test window caption changed and restored; foreground stayed unchanged; disabled router rejected work; destroyed window lease was rejected. | Pass for the disposable owned test window only; no external app was controlled. |
| Signal-processing experiment: `python -B -m multimodal_assistant.signal_analysis` | Exit 0; 16 kHz synthetic signal, 99 frames, 13 MFCC coefficients; SNR 11.0735 dB before and 17.1678 dB after the educational spectral gate. | Pass for the deterministic synthetic experiment only; not live speech, runtime denoising, or ASR accuracy evidence. |

## Physical and UI evidence

| Area | Observed evidence | Status |
|---|---|---|
| Default device state | First app view showed camera off and voice session off. | Verified in the visible app UI. |
| Camera | Explicit Start Camera displayed “Opening camera…” for about 7.5 seconds. No camera image or landmarks appeared. Pause was requested and the UI returned to `camera · closed`. The attempt was stopped before an underlying open/read error could be distinguished from slow initialization. | Not accepted. No inference, calibration, gesture, confusion matrix, loss/reacquisition, lighting, or distance trial. Root cause remains unknown. |
| Hands-free / wake word | The owner clarified that the live utterance was the combined phrase `يا هيفو، اعمل سكرول`, not an isolated wake phrase. The owner heard an unclear spoken response but could not recall its exact wording and felt the language sounded weak/unnatural. On follow-up, the app showed `audio · closed` and `Voice session off`; no Active state was visible, and the viewport still showed top line 1, so no scroll effect was observed. Whether the session was manually disabled or stopped by the app remains unresolved. A later 32-second Listening interval had no confirmed utterance; we then disabled Hands-free and UI reported audio closed. | Incomplete. One combined wake+command utterance was reported; it does not establish isolated wake accuracy, command success, or false-wake rate. 0/10 isolated wake and 0/10 non-wake trials. |
| Arabic TTS | Microsoft Hoda (`ar-EG`) appeared enabled in the installed-voice list. A direct local Windows `System.Speech` playback completed in 5,268 ms; the user reported that it was audible but unclear. A restricted Python helper attempt returned `TTS_STARTED=False`; no conclusion about the already-running app's child-process permissions is drawn from that sandbox result. | Playback verified at the local Windows speech engine; clarity inadequate by user report. App-triggered wake/command TTS, mic/TTS overlap, and re-listen after speech remain unverified. No voice or system setting was changed. |
| UI | At the observed 1536×976 desktop size, the main controls, Arabic command hints, camera area, status labels, and emergency-stop button were visible; the UI responded to clicks. | Partial. No alternate DPI/resolution, minimize/restore, palette, or frozen-worker acceptance. |
| Windows action route | The safe native test above verified only a hidden test window. The actual assistant was not used to open/focus/close another application or to send pointer, scroll, media, or PowerPoint actions. | Incomplete. |

## Resource snapshots

These are brief values displayed by the app, not sustained benchmarks. After the local Vosk model loaded for Hands-free standby, visible snapshots showed approximately 851–855 MB process RSS and 0.0–1.3% app CPU; system CPU snapshots varied from 8–15%. The initial app snapshot showed 40 MB RSS once. No process-tree trend, leak test, actual FPS, latency distribution, GPU metric, Eco/Balanced/Performance comparison, or offline-with-network-disabled run was performed. GPU is **not measured**.

## Release gaps

- Repeat the live sequence with isolated `يا هيفو`, wait for any greeting, then issue `انزل تحت` separately and verify the viewport change. The owner reports one combined `يا هيفو، اعمل سكرول` utterance and an unclear response; the viewport showed no lasting scroll at follow-up. Resolve whether the first session was manually disabled or stopped by the app. Then measure at least 10 isolated wake attempts and 10 non-wake/negative phrases, greeting audibility, three consecutive commands, sleep, timeout, re-wake, expiry rejection, and mic release. Do not count chat dictation as app microphone input.
- Diagnose camera initialization on a confirmed available device; verify preview, positive landmarks, calibration, cursor/gesture effects, 10 repetitions per core gesture where feasible, and actual confusion counts.
- Verify Hands-free app-integrated TTS clarity and echo prevention with the user present. The only confirmed user assessment is that the direct local Hoda playback was audible but unclear.
- Exercise actual app actions on disposable targets, fusion modes, tracking loss/recovery, emergency stop, minimized operation, and DPI variants with observed effects.
- Measure sustained resource and latency data across requested modes/profiles and perform a genuine offline run before making those claims.
- Complete the remaining academic NLP/CV evaluations from held-out, consented data. The executed signal experiment is synthetic only.
- System Tray and Windows autostart remain separate, unimplemented items. Directional media Play/Pause with observed player state remains unverified.

## Files and changes

At the 2026-12-05 checkpoint, no source or test files had been modified. Later camera/audio diagnostic updates are recorded in the dated addendum below. The audit bundle's traceability matrix and performance report are also updated there; this report is staged for the target project root.

## Runtime Fix and Candidate Evaluation Addendum — 2026-12-08

This addendum supersedes the earlier camera and audio observations where newer evidence exists. It does not change the NO-GO decision.

| Area | New evidence | Result |
|---|---|---|
| Camera startup | Diagnostic UI separately reported device open 1686.2 ms, MediaPipe load 1051.2 ms, first frame 1083.8 ms, first hand inference 43.0 ms. The UI retained the summary instead of replacing it with later frame events. | User confirmed a visible camera image, hand, and landmark dots. The prior persistent-looking “Opening camera” state was not reproduced as a continuing hang. This verifies preview and hand landmarks only; calibration, gesture effects, lighting/distance, and gesture accuracy remain untested. |
| Vosk / wake phrase | On a live combined utterance, the UI transcript showed `انزل تحت` without the wake phrase. The app did not execute the scroll command. User also reported the spoken phrase as `Yahivu, انزل تحت.` | Wake detection failed this live attempt; safe rejection worked. No 10-positive/10-negative wake-rate trial was completed. The precise ASR root cause is not yet separated between microphone/VAD capture and model language/phonetic mismatch. |
| Whisper Tiny candidate | Isolated `sherpa-onnx` 2.0.3 CPU runtime and the multilingual int8 model were installed only under `scratch/model_eval`. On the bundled 6.625-second English sample, initialization ranged 0.858–1.185 s and decoding 0.607–2.225 s across runs. Output repeated and truncated the reference sentence, including after increasing the per-stream token cap. | Runtime/model load is proven; these English sample results do not establish Arabic or Egyptian recognition accuracy. A same-utterance live comparison with Vosk is still pending. No production switch was made. |
| Nabra Arabic TTS candidate | The isolated int8 model loaded in about 1.5 s, but sherpa-onnx reported `No lexicon available` and `Failed to convert 'السلام عليكم' to token IDs`; generation returned zero audio samples, including with `lang='ar'`. | No usable speech was produced, so clarity and playback latency cannot be assessed. This candidate is not adopted. Runtime/frontend compatibility remains unresolved. No additional model or service was used. |
| Existing Hoda | Prior direct local playback completed in 5268 ms and the user judged it audible but unclear. A fresh attempt to measure the app helper was blocked before speech: Python received `PermissionError(13, 'Access is denied', WinError 5)` when it attempted to spawn PowerShell. | Earlier user hearing remains the valid quality evidence; this turn adds no playback or latency result. The spawn restriction is an environment limitation and is not proof of a production-app defect. |
| Regression checks | After the camera and audio diagnostic updates, the affected modules passed: 2 audio-diagnostic, 2 camera-diagnostic, and 15 voice-session tests. `compileall -q src scripts tests` passed. | 19 targeted tests passed after the audio update. The full suite was not repeated because the latest changes were covered by the targeted set; no new production code was changed during candidate evaluation. |

### Remaining release blockers

- Complete a live same-audio Vosk/Whisper comparison after the user signals readiness; the comparison harness keeps the 8-second sample in memory and does not write audio to disk. Then verify exact wake-only and wake-plus-command behavior, negation, session continuation, and observed safe scroll effect. The required 10 positive and 10 negative attempts remain incomplete.
- Resolve why the selected sherpa-onnx/Nabra combination cannot phonemize Arabic before judging that model. Hoda remains unclear by user report; no acceptable replacement voice has been demonstrated.
- Continue hardware acceptance for gestures, calibration, Windows actions, fusion modes, tracking loss/reacquisition, and long-run performance. The camera image and landmarks alone do not establish these capabilities.

Decision remains **NO-GO** for final release. The camera measurement and preview/landmark path are accepted; the hands-free and Arabic spoken interaction are not yet accepted.
