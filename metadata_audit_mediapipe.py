"""Metadata-only MediaPipe resolver; never downloads artifact bodies or writes files."""
import json
import re
import urllib.parse
import urllib.request
from collections import defaultdict, deque

from pip._vendor.packaging.markers import default_environment
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.specifiers import SpecifierSet
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename
from pip._vendor.packaging.version import InvalidVersion, Version


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
PYPI_JSON_PATH = re.compile(r"^/pypi/[A-Za-z0-9._-]+(?:/[A-Za-z0-9.!+_-]+)?/json$")


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Decline redirects so urllib cannot issue a second request elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ReadOnlyMetadataClient:
    def __init__(
        self, *, opener=None, max_bytes=30 * 1024 * 1024,
        max_response=8 * 1024 * 1024, max_requests=100,
    ):
        self.opener = opener or urllib.request.build_opener(NoRedirectHandler())
        self.max_bytes = max_bytes
        self.max_response = max_response
        self.max_requests = max_requests
        self.request_count = 0
        self.total_bytes = 0

    def _reserve_request(self):
        if self.request_count >= self.max_requests:
            raise ValueError("metadata request count limit reached")
        self.request_count += 1

    def get_json(self, url):
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != "pypi.org":
            raise ValueError("only HTTPS PyPI JSON metadata is allowed")
        if parsed.query or parsed.fragment or not PYPI_JSON_PATH.fullmatch(parsed.path):
            raise ValueError("only PyPI project/version JSON paths are allowed")
        self._reserve_request()
        remaining = self.max_bytes - self.total_bytes
        if remaining <= 0:
            raise ValueError("metadata byte limit reached")
        limit = min(self.max_response, remaining)
        request = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
        with self.opener.open(request, timeout=20) as response:
            if response.geturl() != url:
                raise ValueError("redirects are not permitted")
            length = response.headers.get("Content-Length")
            declared = int(length) if length and length.isdigit() else None
            if declared is not None and declared > limit:
                raise ValueError("metadata response exceeds remaining byte budget")
            payload = response.read(limit)
            if len(payload) == limit and (declared is None or declared > len(payload)):
                raise ValueError("metadata response reached byte cap; refusing truncated JSON")
        self.total_bytes += len(payload)
        return json.loads(payload)

    def head_model(self):
        parsed = urllib.parse.urlparse(MODEL_URL)
        if parsed.scheme != "https" or parsed.hostname != "storage.googleapis.com":
            raise ValueError("model HEAD host is not allowlisted")
        self._reserve_request()
        request = urllib.request.Request(MODEL_URL, method="HEAD")
        with self.opener.open(request, timeout=20) as response:
            if response.geturl() != MODEL_URL:
                raise ValueError("model redirects are not permitted")
            return {
                "status": response.status,
                "content_length": response.headers.get("Content-Length"),
                "etag": response.headers.get("ETag"),
                "x_goog_hash": response.headers.get("x-goog-hash"),
                "content_type": response.headers.get("Content-Type"),
                "final_url": response.geturl(),
            }


def _normalize_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def resolve_media_pipe_metadata(client=None):
    client = client or ReadOnlyMetadataClient()
    environment = default_environment()
    environment.update({
        "implementation_name": "cpython",
        "python_version": "3.11",
        "python_full_version": "3.11.9",
        "sys_platform": "win32",
        "platform_system": "Windows",
        "platform_machine": "AMD64",
        "extra": "",
    })
    priority = {tag: index for index, tag in enumerate(sys_tags())}
    constraints = defaultdict(list)
    selected = {}
    queue = deque([Requirement("mediapipe==0.10.33")])

    def wheel_choice(files):
        matches = []
        for file in files:
            if file.get("packagetype") != "bdist_wheel" or file.get("yanked", False):
                continue
            try:
                _, _, _, tags = parse_wheel_filename(file["filename"])
            except Exception:
                continue
            rank = min((priority[tag] for tag in tags if tag in priority), default=None)
            if rank is not None:
                matches.append((rank, file.get("size", 0), file))
        return min(matches, key=lambda row: (row[0], row[1]))[2] if matches else None

    while queue:
        requirement = queue.popleft()
        if requirement.marker and not requirement.marker.evaluate(environment):
            continue
        name = _normalize_name(requirement.name)
        constraints[name].append(requirement)
        if name in selected:
            version = Version(selected[name]["version"])
            if not all(r.specifier.contains(version, prereleases=True) for r in constraints[name]):
                raise ValueError(f"conflicting constraints for {name}: {constraints[name]}")
            continue

        project_url = f"https://pypi.org/pypi/{urllib.parse.quote(name)}/json"
        project = client.get_json(project_url)
        candidates = []
        for raw_version in project.get("releases", {}):
            try:
                version = Version(raw_version)
            except InvalidVersion:
                continue
            if version.is_prerelease or not all(
                req.specifier.contains(version, prereleases=False) for req in constraints[name]
            ):
                continue
            candidates.append(version)

        chosen = None
        for version in sorted(candidates, reverse=True):
            wheel = wheel_choice(project["releases"].get(str(version), []))
            if wheel is None:
                continue
            metadata = (
                project if str(version) == project["info"]["version"]
                else client.get_json(
                    f"https://pypi.org/pypi/{urllib.parse.quote(name)}/{urllib.parse.quote(str(version))}/json"
                )
            )
            requires_python = metadata["info"].get("requires_python")
            if requires_python and not SpecifierSet(requires_python).contains("3.11.9"):
                continue
            chosen = (version, metadata, wheel)
            break
        if chosen is None:
            raise ValueError(f"no compatible published wheel found for {name}")

        version, metadata, wheel = chosen
        info = metadata["info"]
        record = {
            "name": name,
            "version": str(version),
            "filename": wheel["filename"],
            "size": wheel["size"],
            "sha256": wheel["digests"]["sha256"],
            "url": wheel["url"],
            "requires_python": info.get("requires_python"),
            "license": info.get("license"),
            "license_classifiers": [c for c in info.get("classifiers", []) if c.startswith("License ::")],
            "requires_dist": info.get("requires_dist") or [],
            "yanked": wheel.get("yanked", False),
        }
        selected[name] = record
        for raw_dependency in record["requires_dist"]:
            dependency = Requirement(raw_dependency)
            if dependency.marker is None or dependency.marker.evaluate(environment):
                queue.append(dependency)

    model_headers = client.head_model()
    return {
        "candidate_only_not_a_lock": True,
        "target": "CPython 3.11.9 Windows AMD64",
        "packages": sorted(selected.values(), key=lambda row: row["name"]),
        "metadata_get_requests": client.request_count - 1,
        "metadata_bytes": client.total_bytes,
        "read_limits_bytes": {"per_response": client.max_response, "total": client.max_bytes},
        "google_model_head": model_headers,
        "artifact_bodies_requested": False,
        "install_performed": False,
        "pip_check_performed": False,
    }


if __name__ == "__main__":
    print(json.dumps(resolve_media_pipe_metadata(), indent=2, sort_keys=True))
