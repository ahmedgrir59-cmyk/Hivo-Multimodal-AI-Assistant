"""Download-only fetcher for the pinned MediaPipe T03 evaluation assets."""
from __future__ import annotations

import base64
from email.parser import BytesParser
import hashlib
import json
import os
import re
import shutil
import struct
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from pip._vendor.packaging.markers import Marker, default_environment
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.specifiers import SpecifierSet
from pip._vendor.packaging.tags import Tag, parse_tag
from pip._vendor.packaging.utils import parse_wheel_filename
from pip._vendor.packaging.version import Version


ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "mediapipe_asset_manifest.json"
PYPI_JSON_BASE = "https://pypi.org/pypi"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MAX_METADATA_RESPONSE = 8_000_000
MAX_METADATA_TOTAL = 30_000_000
MAX_NETWORK_TOTAL = 120_000_000
MAX_REQUESTS = 40
CHUNK_SIZE = 64 * 1024
LOCK_PATH = ROOT / "requirements-t03-mediapipe.lock"


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _target_environment(target: dict) -> dict:
    env = default_environment()
    env.update(target)
    env["extra"] = ""
    return env


def _target_tags(target: dict) -> set[Tag]:
    py_major, py_minor = (int(part) for part in target["python_version"].split("."))
    python_tag = f"cp{py_major}{py_minor}"
    platform = "win_amd64" if target["platform_machine"].lower() == "amd64" else None
    if target["sys_platform"] != "win32" or platform is None:
        raise ValueError("this asset manifest targets Windows AMD64 only")
    tags = {Tag(python_tag, python_tag, platform), Tag("py3", "none", platform)}
    tags.update(Tag(f"cp{py_major}{minor}", "abi3", platform) for minor in range(7, py_minor + 1))
    tags.update(parse_tag("py3-none-any"))
    tags.update(parse_tag("py2.py3-none-any"))
    return tags


def validate_wheel_record(entry: dict, record: dict, target: dict) -> bool:
    if record.get("filename") != entry["filename"]:
        raise ValueError(f"wheel filename mismatch for {entry['name']}")
    if record.get("packagetype") != "bdist_wheel":
        raise ValueError(f"not a wheel for {entry['name']}")
    if record.get("yanked", False):
        raise ValueError(f"yanked wheel for {entry['name']}")
    if record.get("size") != entry["size"]:
        raise ValueError(f"wheel size mismatch for {entry['name']}")
    if record.get("digests", {}).get("sha256") != entry["sha256"]:
        raise ValueError(f"wheel SHA-256 mismatch for {entry['name']}")
    try:
        _, _, _, tags = parse_wheel_filename(record["filename"])
    except Exception as exc:
        raise ValueError(f"invalid wheel filename for {entry['name']}") from exc
    if not tags.intersection(_target_tags(target)):
        raise ValueError(f"wheel tag is incompatible with target for {entry['name']}")
    requires_python = record.get("requires_python")
    if requires_python and not SpecifierSet(requires_python).contains(target["python_full_version"]):
        raise ValueError(f"Requires-Python excludes target for {entry['name']}")
    return True


def validate_candidate_closure(packages: list[dict], root_name: str, target: dict) -> set[str]:
    by_name = {}
    for item in packages:
        name = _normalize_name(item["name"])
        if name in by_name:
            raise ValueError(f"duplicate pinned package: {name}")
        by_name[name] = item
        Version(item["version"])

    opencv_names = {
        name for name in by_name
        if name in {
            "opencv-python", "opencv-python-headless",
            "opencv-contrib-python", "opencv-contrib-python-headless",
        }
    }
    if len(opencv_names) != 1 or "opencv-contrib-python" not in opencv_names:
        raise ValueError("candidate must contain exactly one OpenCV distribution: opencv-contrib-python")

    env = _target_environment(target)
    requested_extras = {name: set() for name in by_name}
    reached = set()
    processed = set()
    queue = [(_normalize_name(root_name), frozenset())]

    while queue:
        name, active_extras = queue.pop(0)
        if name not in by_name:
            raise ValueError(f"active dependency is not pinned: {name}")
        item = by_name[name]
        reached.add(name)
        if not active_extras.issubset(set(item.get("provides_extra", []))):
            missing = sorted(active_extras - set(item.get("provides_extra", [])))
            raise ValueError(f"requested extra unavailable for {name}: {missing}")
        new_extras = set(active_extras) - requested_extras[name]
        if name in processed and not new_extras:
            continue
        requested_extras[name].update(active_extras)
        processed.add(name)

        for raw_requirement in item.get("requires_dist", []):
            req = Requirement(raw_requirement)
            marker_contexts = [""] + sorted(requested_extras[name])
            active = req.marker is None or any(
                req.marker.evaluate({**env, "extra": extra}) for extra in marker_contexts
            )
            if not active:
                continue
            dependency = _normalize_name(req.name)
            if dependency not in by_name:
                raise ValueError(f"active dependency is not pinned: {dependency} ({raw_requirement})")
            version = Version(by_name[dependency]["version"])
            if req.specifier and not req.specifier.contains(version, prereleases=True):
                raise ValueError(f"pinned version violates {raw_requirement}: {version}")
            dependency_extras = set(req.extras)
            if not dependency_extras.issubset(set(by_name[dependency].get("provides_extra", []))):
                raise ValueError(f"requested extra unavailable for {dependency}: {sorted(dependency_extras)}")
            if dependency_extras - requested_extras[dependency]:
                requested_extras[dependency].update(dependency_extras)
                queue.append((dependency, frozenset(requested_extras[dependency])))
            elif dependency not in processed:
                queue.append((dependency, frozenset(requested_extras[dependency])))

    unreachable = set(by_name) - reached
    if unreachable:
        raise ValueError(f"unreachable packages in candidate: {sorted(unreachable)}")
    return reached


def crc32c(data: bytes, crc: int = 0) -> int:
    """Return CRC32C (Castagnoli), compatible with Google's x-goog-hash header."""
    value = crc ^ 0xFFFFFFFF
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
    return value ^ 0xFFFFFFFF


def _crc32c_update(previous: int, chunk: bytes) -> int:
    return crc32c(chunk, previous)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _crc32c_file(path: Path) -> str:
    crc = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            crc = _crc32c_update(crc, chunk)
    return base64.b64encode(struct.pack(">I", crc)).decode("ascii")


def _verify_existing(path: Path, entry: dict, expected_crc32c: str | None = None) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"existing destination differs from pinned artifact: {path}")
    if entry.get("sha256") and _sha256_file(path) != entry["sha256"]:
        raise ValueError(f"existing destination differs from pinned artifact: {path}")
    if expected_crc32c and _crc32c_file(path) != expected_crc32c:
        raise ValueError(f"existing model differs from Google CRC32C: {path}")
    return True


class BoundedClient:
    def __init__(self, opener=None):
        self.opener = opener or urllib.request.build_opener(NoRedirectHandler())
        self.requests = 0
        self.metadata_bytes = 0
        self.artifact_bytes = 0

    def _open(self, url):
        if self.requests >= MAX_REQUESTS:
            raise ValueError("request limit exceeded")
        self.requests += 1
        return self.opener.open(urllib.request.Request(url, method="GET"), timeout=30)

    def consume_response(self, response, entry: dict, expected_crc32c: str | None, write_chunk):
        if response.status != 200:
            raise ValueError(f"asset source returned HTTP {response.status}")
        length = response.headers.get("Content-Length")
        if not length or not length.isdigit() or int(length) != entry["size"]:
            raise ValueError("asset Content-Length differs from the manifest")
        if expected_crc32c:
            advertised = response.headers.get("x-goog-hash", "")
            expected_token = f"crc32c={expected_crc32c}"
            if expected_token not in [part.strip() for part in advertised.split(",")]:
                raise ValueError("Google CRC32C header differs from the manifest")

        sha = hashlib.sha256()
        written = 0
        crc = 0
        while written < entry["size"]:
            artifact_remaining = entry["size"] - written
            network_remaining = MAX_NETWORK_TOTAL - self.metadata_bytes - self.artifact_bytes
            read_size = min(CHUNK_SIZE, artifact_remaining, network_remaining)
            if read_size <= 0:
                raise ValueError("artifact/network byte cap reached before asset completion")
            chunk = response.read(read_size)
            if not chunk:
                break
            written += len(chunk)
            self.artifact_bytes += len(chunk)
            sha.update(chunk)
            crc = _crc32c_update(crc, chunk)
            write_chunk(chunk)
        if written != entry["size"]:
            raise ValueError("asset ended before its pinned byte size")
        actual_sha = sha.hexdigest()
        if entry.get("sha256") and actual_sha != entry["sha256"]:
            raise ValueError("asset SHA-256 does not match PyPI")
        actual_crc_b64 = base64.b64encode(struct.pack(">I", crc)).decode("ascii")
        if expected_crc32c and actual_crc_b64 != expected_crc32c:
            raise ValueError("downloaded Google model CRC32C mismatch")
        return {"size": written, "sha256": actual_sha,
                "crc32c": actual_crc_b64 if expected_crc32c else None}

    def get_pypi_json(self, project: str, version: str) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", project) or not re.fullmatch(r"[A-Za-z0-9.!+_-]+", version):
            raise ValueError("invalid fixed PyPI project/version")
        url = f"{PYPI_JSON_BASE}/{urllib.parse.quote(project)}/{urllib.parse.quote(version)}/json"
        with self._open(url) as response:
            if response.geturl() != url:
                raise ValueError("PyPI metadata redirect refused")
            if response.status != 200:
                raise ValueError(f"PyPI metadata returned HTTP {response.status}")
            length = response.headers.get("Content-Length")
            declared = int(length) if length and length.isdigit() else None
            if declared is not None and declared > MAX_METADATA_RESPONSE:
                raise ValueError("PyPI metadata response exceeds per-response cap")
            remaining = MAX_METADATA_TOTAL - self.metadata_bytes
            limit = min(MAX_METADATA_RESPONSE, remaining)
            if limit <= 0:
                raise ValueError("PyPI metadata total cap reached")
            payload = response.read(limit)
            if len(payload) == limit and (declared is None or declared > limit):
                raise ValueError("PyPI metadata reaches remaining byte cap; refusing truncated JSON")
        self.metadata_bytes += len(payload)
        if self.metadata_bytes + self.artifact_bytes > MAX_NETWORK_TOTAL:
            raise ValueError("combined network byte cap exceeded")
        return json.loads(payload)

    def fetch_asset(self, url: str, entry: dict, destination: Path, expected_crc32c: str | None = None):
        parsed = urllib.parse.urlparse(url)
        allowed_host = "storage.googleapis.com" if expected_crc32c else "files.pythonhosted.org"
        if parsed.scheme != "https" or parsed.hostname != allowed_host or parsed.query or parsed.fragment:
            raise ValueError("asset URL is outside the fixed HTTPS source allowlist")
        if expected_crc32c and url != MODEL_URL:
            raise ValueError("model URL differs from the one pinned Google object")
        if Path(urllib.parse.unquote(parsed.path)).name != entry["filename"]:
            raise ValueError("asset filename differs from the pinned manifest")
        if _verify_existing(destination, entry, expected_crc32c):
            return {"status": "already_verified", "sha256": _sha256_file(destination),
                    "crc32c": expected_crc32c}

        destination.parent.mkdir(parents=True, exist_ok=True)
        part_path = destination.with_name(destination.name + ".part")
        if part_path.exists():
            raise ValueError(f"partial destination already exists; inspect manually: {part_path}")
        created_part = False
        try:
            with self._open(url) as response:
                if response.geturl() != url:
                    raise ValueError("asset redirect refused")
                with part_path.open("xb") as output:
                    created_part = True
                    result = self.consume_response(response, entry, expected_crc32c, output.write)
                    output.flush()
                    os.fsync(output.fileno())
            os.replace(part_path, destination)
            return {"status": "downloaded", **result}
        except Exception:
            if created_part:
                part_path.unlink(missing_ok=True)
            raise


def _read_manifest(path: Path = MANIFEST_PATH) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict) -> int:
    if manifest.get("target") != {
        "implementation_name": "cpython", "python_version": "3.11",
        "python_full_version": "3.11.9", "sys_platform": "win32",
        "platform_system": "Windows", "platform_machine": "AMD64",
        "os_name": "nt", "extra": "",
    }:
        raise ValueError("manifest target must be CPython 3.11 Windows AMD64")
    wheels = manifest.get("wheels", [])
    names = [_normalize_name(item.get("name", "")) for item in wheels]
    if len(names) != len(set(names)):
        raise ValueError("manifest contains duplicate wheel projects")
    filenames = [item.get("filename") for item in wheels]
    if len(filenames) != len(set(filenames)):
        raise ValueError("manifest contains duplicate wheel filenames")
    pins = { _normalize_name(item["name"]): item["version"] for item in wheels }
    if pins.get("mediapipe") != "0.10.33" or pins.get("numpy") != "2.2.6":
        raise ValueError("manifest must pin MediaPipe 0.10.33 and NumPy 2.2.6")
    if pins.get("opencv-contrib-python") != "4.10.0.84":
        raise ValueError("manifest must pin OpenCV-contrib 4.10.0.84")
    if sum(name in {
        "opencv-python", "opencv-python-headless", "opencv-contrib-python",
        "opencv-contrib-python-headless",
    } for name in names) != 1:
        raise ValueError("manifest must contain exactly one OpenCV distribution")
    for item in wheels:
        if not re.fullmatch(r"[0-9a-f]{64}", item.get("sha256", "")):
            raise ValueError(f"invalid PyPI SHA-256 for {item.get('name')}")
        if item.get("size", 0) <= 0 or Path(item.get("filename", "")).name != item.get("filename"):
            raise ValueError(f"invalid wheel size/filename for {item.get('name')}")
        _, _, _, tags = parse_wheel_filename(item["filename"])
        if not tags.intersection(_target_tags(manifest["target"])):
            raise ValueError(f"wheel is incompatible with target: {item['filename']}")
        reuse_path = item.get("reuse_local_path")
        if reuse_path and (
            Path(reuse_path).is_absolute() or ".." in Path(reuse_path).parts
            or Path(reuse_path).parts[0] != "wheelhouse-g0-cv-audio"
            or Path(reuse_path).name != item["filename"]
            or item.get("pypi_yanked") is not False
        ):
            raise ValueError(f"local reuse path is outside the approved wheelhouse: {reuse_path}")
    model = manifest.get("model", {})
    if model.get("url") != MODEL_URL or model.get("filename") != "hand_landmarker.task":
        raise ValueError("manifest model URL must be the fixed Google task asset")
    if model.get("size") != 7_819_105 or model.get("crc32c_base64") != "jJyZRw==":
        raise ValueError("manifest model size/CRC32C differs from the recorded Google HEAD")
    if model.get("sha256") is not None:
        raise ValueError("no publisher SHA-256 is recorded for the Google model")
    if manifest.get("destinations") != {
        "wheelhouse": "wheelhouse-t03-mediapipe",
        "model": "models-mediapipe/hand_landmarker.task",
    }:
        raise ValueError("manifest destinations must remain fixed inside the project")

    budgets = manifest.get("budgets", {})
    total_wheels = sum(item["size"] for item in wheels)
    reused_bytes = sum(item["size"] for item in wheels if item.get("reuse_local_path"))
    network_artifacts = total_wheels - reused_bytes + model["size"]
    destination_bytes = total_wheels + model["size"]
    expected_budgets = {
        "wheel_bytes_including_reused": total_wheels,
        "model_bytes": model["size"],
        "network_artifact_bytes_after_reuse": network_artifacts,
        "new_local_bytes_including_reused_wheels": destination_bytes,
    }
    for key, expected in expected_budgets.items():
        if budgets.get(key) != expected:
            raise ValueError(f"manifest budget mismatch: {key} expected {expected}")
    if budgets.get("maximum_metadata_bytes", 0) + network_artifacts > budgets.get("maximum_network_bytes", 0):
        raise ValueError("manifest metadata and artifact budget exceeds maximum network budget")
    if budgets.get("maximum_destination_bytes", 0) < destination_bytes:
        raise ValueError("manifest destination budget is below expected footprint")
    if budgets.get("maximum_requests") != MAX_REQUESTS:
        raise ValueError("manifest request budget differs from downloader hard cap")
    if budgets.get("maximum_metadata_response_bytes") != MAX_METADATA_RESPONSE:
        raise ValueError("manifest metadata response budget differs from downloader hard cap")
    return len(wheels)


def validate_lock_consistency(manifest: dict, lock_text: str) -> bool:
    entries = {}
    lines = lock_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        if not line.endswith("\\") or "==" not in line:
            raise ValueError("malformed hashed requirements entry")
        requirement = line[:-1].strip()
        name, version = requirement.split("==", 1)
        if index >= len(lines):
            raise ValueError("hash missing for pinned requirement")
        hash_line = lines[index].strip()
        index += 1
        match = re.fullmatch(r"--hash=sha256:([0-9a-f]{64})", hash_line)
        if not match:
            raise ValueError("malformed SHA-256 requirement hash")
        normalized = _normalize_name(name)
        if normalized in entries:
            raise ValueError(f"duplicate pinned requirement: {normalized}")
        entries[normalized] = (version, match.group(1))
    expected = {
        _normalize_name(item["name"]): (item["version"], item["sha256"])
        for item in manifest["wheels"]
    }
    if entries != expected:
        raise ValueError("hashed requirements file does not match pinned manifest")
    return True


def require_free_space(manifest: dict, available_bytes: int | None = None, root: Path = ROOT) -> int:
    if available_bytes is None:
        available_bytes = shutil.disk_usage(root).free
    required = manifest["budgets"]["maximum_destination_bytes"]
    if available_bytes < required:
        raise ValueError(
            f"insufficient free space: need {required} bytes, found {available_bytes} bytes"
        )
    return available_bytes


def _fetch_and_validate_metadata(client: BoundedClient, manifest: dict, root: Path = ROOT) -> list[dict]:
    metadata = []
    for entry in manifest["wheels"]:
        project = entry["name"]
        version = entry["version"]
        local_source = entry.get("reuse_local_path")
        if local_source:
            local_path = root / local_source
            if not _verify_existing(local_path, entry):
                raise ValueError(f"reusable local wheel missing or changed: {local_path}")
            with zipfile.ZipFile(local_path) as wheel:
                candidates = [name for name in wheel.namelist()
                              if name.endswith(".dist-info/METADATA")]
                if len(candidates) != 1:
                    raise ValueError(f"wheel metadata is ambiguous for {project}")
                metadata_bytes = wheel.read(candidates[0])
                message = BytesParser().parsebytes(metadata_bytes)
            if _normalize_name(message.get("Name", "")) != _normalize_name(project):
                raise ValueError(f"local wheel project mismatch for {project}")
            if message.get("Version") != version:
                raise ValueError(f"local wheel version mismatch for {project}")
            metadata.append({
                "name": project,
                "version": version,
                "requires_dist": message.get_all("Requires-Dist", []),
                "provides_extra": message.get_all("Provides-Extra", []),
                "license": message.get("License"),
                "license_expression": message.get("License-Expression"),
                "license_files": message.get_all("License-File", []),
                "url": None,
                "core_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
            })
            continue
        release = client.get_pypi_json(project, version)
        info = release.get("info", {})
        if info.get("name", "").lower().replace("_", "-") != project.replace("_", "-"):
            raise ValueError(f"PyPI project mismatch for {project}")
        if info.get("version") != version:
            raise ValueError(f"PyPI version mismatch for {project}")
        record = next((item for item in release.get("urls", [])
                       if item.get("filename") == entry["filename"]), None)
        if record is None:
            raise ValueError(f"pinned wheel is absent from PyPI release: {entry['filename']}")
        validate_wheel_record(entry, record, manifest["target"])
        metadata.append({
            "name": project,
            "version": version,
            "requires_dist": info.get("requires_dist") or [],
            "provides_extra": info.get("provides_extra") or [],
            "license": info.get("license"),
            "license_expression": info.get("license_expression"),
            "license_files": info.get("license_files") or [],
            "url": record["url"],
            "core_metadata_sha256": (record.get("core-metadata") or {}).get("sha256"),
        })
    validate_candidate_closure(metadata, manifest["root_package"], manifest["target"])
    return metadata


def download_assets(manifest: dict | None = None, *, root: Path = ROOT, opener=None) -> dict:
    manifest = manifest or _read_manifest()
    validate_manifest(manifest)
    require_free_space(manifest, root=root)
    receipt_path = root / manifest["destinations"]["model"]
    receipt_path = receipt_path.parent / "asset-download-receipt.json"
    if receipt_path.exists():
        raise ValueError(f"download receipt already exists; inspect it before another run: {receipt_path}")
    lock_path = root / LOCK_PATH.name
    if lock_path.is_file():
        validate_lock_consistency(manifest, lock_path.read_text(encoding="utf-8"))
    client = BoundedClient(opener=opener)
    metadata = _fetch_and_validate_metadata(client, manifest, root)
    by_name = {_normalize_name(item["name"]): item for item in metadata}
    wheel_dir = root / manifest["destinations"]["wheelhouse"]
    model_path = root / manifest["destinations"]["model"]
    wheel_results = []

    planned_network = manifest["budgets"]["network_artifact_bytes_after_reuse"]
    if planned_network + MAX_METADATA_TOTAL > MAX_NETWORK_TOTAL:
        raise ValueError("manifest artifact plus metadata budget exceeds hard network cap")
    for entry in manifest["wheels"]:
        dest = wheel_dir / entry["filename"]
        if _verify_existing(dest, entry):
            wheel_results.append({"filename": entry["filename"], "status": "already_verified"})
            continue
        local_source = entry.get("reuse_local_path")
        if local_source:
            source = root / local_source
            if not _verify_existing(source, entry):
                raise ValueError(f"local wheel no longer matches manifest: {source}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as stream:
                payload = stream.read(entry["size"] + 1)
            if len(payload) != entry["size"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise ValueError(f"local wheel changed while copying: {source}")
            part = dest.with_name(dest.name + ".part")
            if part.exists():
                raise ValueError(f"partial destination already exists; inspect manually: {part}")
            try:
                with part.open("xb") as output:
                    output.write(payload)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(part, dest)
            except Exception:
                part.unlink(missing_ok=True)
                raise
            wheel_results.append({"filename": entry["filename"], "status": "reused_local_verified"})
            continue
        wheel_metadata = by_name[_normalize_name(entry["name"])]
        result = client.fetch_asset(wheel_metadata["url"], entry, dest)
        wheel_results.append({"filename": entry["filename"], **result})

    model = manifest["model"]
    model_result = client.fetch_asset(
        model["url"], model, model_path, expected_crc32c=model["crc32c_base64"]
    )
    receipt = {
        "target": manifest["target"],
        "wheel_metadata": metadata,
        "wheels": wheel_results,
        "model": {"filename": model["filename"], "local_sha256": model_result["sha256"],
                  "size": model["size"], "crc32c_base64": model_result.get("crc32c")},
        "network": {"requests": client.requests, "metadata_bytes": client.metadata_bytes,
                    "artifact_bytes": client.artifact_bytes},
        "install_performed": False,
        "devices_opened": False,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8"
    )
    return receipt


if __name__ == "__main__":
    print(json.dumps(download_assets(), indent=2, sort_keys=True))
