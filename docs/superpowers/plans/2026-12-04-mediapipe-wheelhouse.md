# MediaPipe Isolated Wheelhouse Preparation Plan

> **For agentic workers:** Native execution is already authorized for this bounded task; steps use checkbox syntax for review.

**Goal:** Prepare a pinned, hash-verified CPython 3.11 Windows x64 MediaPipe 0.10.33 asset set and a download-only tool for an isolated future smoke test.

**Architecture:** Keep the current `.venv` unchanged. Pin the direct stack to MediaPipe 0.10.33, NumPy 2.2.6, and one OpenCV distribution (`opencv-contrib-python` 4.10.0.84); add the exact marker-selected transitive wheels from PyPI metadata. A fixed manifest drives a download-only script for missing wheels and the Google task model, with local-wheel reuse, byte budgets, SHA-256 checks, and Google size/CRC32C validation.

**Tech Stack:** Python 3.11.9 x64; stdlib urllib/hashlib/JSON; PyPI JSON metadata and wheels; Google Cloud Storage object; pip hash-pinned requirements for later offline installation.

**Spec:** Dot's latest T03 handoff instruction and `00_MASTER.md`, `01_EXECUTION.md`, `02_STATUS.md`, `03_HANDOFF.md`, `04_DECISIONS.md`.

## Global Constraints
- Local, free runtime; no paid API or required external service at runtime.
- No Hivo/mobile, UI, camera, microphone, OS input, Windows settings change, or install in this task.
- Leave `.venv` unchanged; use only `.venv-mediapipe` for a later separately reviewed offline install.
- Exactly one OpenCV distribution per environment; reuse verified local NumPy/cffi/pycparser/sounddevice wheels.
- Download only exact pinned PyPI wheels and the versioned Google model after one explicit Codex network approval.
- Never claim a hash for the Google object is publisher-signed: check its documented byte count and CRC32C, then record a local SHA-256.

## Review Focus
- A wrong wheel tag, yanked release, dependency marker, or extras edge must stop manifest generation.
- Local wheels may be reused only when filename, size, and SHA-256 match the manifest.
- Any redirect, unexpected host/path, content-length mismatch, oversized payload, SHA-256 mismatch, Google CRC32C mismatch, or partial write must abort and clean only this run's `.part` files.
- The download command must not create or activate a venv, install packages, open devices, or dispatch OS input.
- License review must distinguish local evaluation from redistribution and preserve bundled third-party notices.

---

### Task 1: Freeze and validate the candidate closure

**Files:**
- Create: `requirements-t03-mediapipe.lock`
- Create: `mediapipe_asset_manifest.json`
- Test: `tests/test_mediapipe_manifest.py`

**Interfaces:**
- Target marker: CPython 3.11.9, `sys_platform=win32`, `platform_machine=AMD64`.
- Pin MediaPipe 0.10.33, NumPy 2.2.6, OpenCV-contrib 4.10.0.84; include every marker-applicable transitive wheel with `==` and PyPI SHA-256.
- Manifest records source URL policy, wheel filename, expected byte size, SHA-256, license metadata/review state, local reusable path if applicable, and Google model expected size/CRC32C.

- [ ] Verify the targeted PyPI wheels exist, are not yanked, satisfy CPython/Windows x64 wheel tags, and their `Requires-Dist` markers/extras close over the selected pinned set.
- [ ] Add failing assertions for single OpenCV distribution, all pins hashed, marker closure, local reuse hash/size, and asset budget.
- [ ] Run the focused manifest tests and confirm RED for the missing manifest/validator.
- [ ] Write the manifest and lock; run focused tests and confirm GREEN.

### Task 2: Add a fixed-source, download-only asset fetcher

**Files:**
- Create: `download_mediapipe_assets.py`
- Test: `tests/test_mediapipe_download.py`
- Modify: `.gitignore`, `02_STATUS.md`, `03_HANDOFF.md`, `04_DECISIONS.md`

**Interfaces:**
- `download_assets(manifest, opener, root, sink=...) -> DownloadSummary`; tests inject a fake opener and an in-memory sink. Production defaults target `wheelhouse-t03-mediapipe/` and `models-mediapipe/hand_landmarker.task` only.
- Re-hash matching local wheels and copy them into the isolated wheelhouse; fetch only missing wheels from official PyPI file URLs; fetch the exact Google model URL once.
- Check no redirects, exact URL host/path, status, declared/actual size, total cap, wheel SHA-256, and model CRC32C; emit model local SHA-256 after successful validation.

- [ ] Add failing fake-transport tests for allowed/blocked hosts, redirect denial, reused wheel match/mismatch, exact bytes/hash, byte caps, model CRC32C, and cleanup after failure.
- [ ] Implement the minimal fixed manifest downloader.
- [ ] Run focused tests and full suite; confirm tests used no network and no device/OS input.
- [ ] Submit one Codex approval request for the exact download-only command. Do not install in the request.

## Verification
- Candidate wheel bytes (including verified existing local wheels): 89,927,894.
- Google model bytes from the recorded official HEAD: 7,819,105.
- Expected network artifact payload after local reuse: 83,582,218 bytes; cap at 90,000,000 bytes. New local artifact footprint after copying reusable wheels: 97,746,999 bytes; enforce a 110,000,000-byte destination cap.
- Verify manifest closure locally and run the downloader tests; do not run device or application inference tests.
- After explicit download approval only, run the downloader once and record output/hash evidence. Offline install and `pip check` are a later step after the owner/Dot reviews the assets.
