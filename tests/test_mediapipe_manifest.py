import unittest
import json
from pathlib import Path

from download_mediapipe_assets import (
    MANIFEST_PATH,
    LOCK_PATH,
    validate_candidate_closure,
    validate_lock_consistency,
    validate_manifest,
    require_free_space,
    validate_wheel_record,
)


TARGET = {
    "implementation_name": "cpython",
    "python_version": "3.11",
    "python_full_version": "3.11.9",
    "sys_platform": "win32",
    "platform_system": "Windows",
    "platform_machine": "AMD64",
    "os_name": "nt",
    "extra": "",
}


def package(name, version, requires_dist=(), provides_extra=()):
    return {
        "name": name,
        "version": version,
        "requires_dist": list(requires_dist),
        "provides_extra": list(provides_extra),
    }


class MediaPipeManifestTests(unittest.TestCase):
    def test_checked_in_manifest_pins_the_requested_stack_and_balances_budgets(self):
        manifest = json.loads(Path(MANIFEST_PATH).read_text(encoding="utf-8"))

        self.assertEqual(validate_manifest(manifest), 18)
        pins = {item["name"]: item["version"] for item in manifest["wheels"]}
        self.assertEqual(pins["mediapipe"], "0.10.33")
        self.assertEqual(pins["numpy"], "2.2.6")
        self.assertEqual(pins["opencv-contrib-python"], "4.10.0.84")

    def test_hashed_requirements_file_matches_manifest_exactly(self):
        manifest = json.loads(Path(MANIFEST_PATH).read_text(encoding="utf-8"))
        lock_text = Path(LOCK_PATH).read_text(encoding="utf-8")

        self.assertTrue(validate_lock_consistency(manifest, lock_text))
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_lock_consistency(manifest, lock_text.replace("numpy==2.2.6", "numpy==2.2.5"))

    def test_manifest_budget_rejects_wrong_expected_payload_or_destination(self):
        manifest = json.loads(Path(MANIFEST_PATH).read_text(encoding="utf-8"))
        manifest["budgets"]["network_artifact_bytes_after_reuse"] -= 1

        with self.assertRaisesRegex(ValueError, "budget"):
            validate_manifest(manifest)

    def test_refuses_download_when_free_space_is_below_full_destination_cap(self):
        manifest = json.loads(Path(MANIFEST_PATH).read_text(encoding="utf-8"))

        with self.assertRaisesRegex(ValueError, "free space"):
            require_free_space(manifest, available_bytes=109_999_999)
        self.assertEqual(require_free_space(manifest, available_bytes=110_000_000), 110_000_000)

    def test_fixed_stack_closes_active_windows_dependencies_and_ignores_unrequested_extras(self):
        manifest = [
            package("mediapipe", "0.10.33", [
                "numpy", "opencv-contrib-python", "sounddevice~=0.5",
                "matplotlib", "absl-py~=2.3", "flatbuffers~=25.9",
            ]),
            package("numpy", "2.2.6"),
            package("opencv-contrib-python", "4.10.0.84", [
                "numpy>=1.23.5; python_version >= '3.11'",
            ]),
            package("sounddevice", "0.5.6", [
                "cffi", "numpy; extra == 'numpy'",
            ], ["numpy"]),
            package("cffi", "2.1.1", ["pycparser>=2.22"]),
            package("pycparser", "3.12"),
            package("matplotlib", "3.11.2", [
                "contourpy>=1.0.1", "cycler>=0.10", "fonttools>=4.22",
                "kiwisolver>=1.3.1", "numpy>=1.25", "packaging>=20",
                "pillow>=8", "pyparsing>=3", "python-dateutil>=2.7",
                "tzdata>=2022.7; sys_platform == 'win32'",
            ]),
            package("absl-py", "2.5.1"),
            package("flatbuffers", "25.12.19"),
            package("contourpy", "1.3.3", ["numpy>=1.25"]),
            package("cycler", "0.12.1"),
            package("fonttools", "4.69.1"),
            package("kiwisolver", "1.5.1"),
            package("packaging", "26.4"),
            package("pillow", "13.0.0"),
            package("pyparsing", "3.3.3"),
            package("python-dateutil", "4.0.0", [
                "tzdata>=2022.7; sys_platform == 'win32'",
            ]),
            package("tzdata", "2026.6"),
        ]

        result = validate_candidate_closure(manifest, "mediapipe", TARGET)

        self.assertEqual(result, {item["name"] for item in manifest})

    def test_rejects_an_active_requirement_missing_from_pinned_candidate(self):
        manifest = [package("mediapipe", "0.10.33", ["numpy", "matplotlib>=3.0"]),
                    package("numpy", "2.2.6"),
                    package("opencv-contrib-python", "4.10.0.84")]

        with self.assertRaisesRegex(ValueError, "matplotlib"):
            validate_candidate_closure(manifest, "mediapipe", TARGET)

    def test_propagates_requested_extras_and_checks_their_requirements(self):
        manifest = [
            package("mediapipe", "0.10.33", ["renderer[fast]", "opencv-contrib-python"]),
            package("renderer", "1.0", ["accelerator>=2; extra == 'fast'"], ["fast"]),
            package("accelerator", "2.1"),
            package("opencv-contrib-python", "4.10.0.84"),
        ]

        self.assertEqual(
            validate_candidate_closure(manifest, "mediapipe", TARGET),
            {"mediapipe", "renderer", "accelerator", "opencv-contrib-python"},
        )

    def test_rejects_missing_provided_extra(self):
        manifest = [package("mediapipe", "0.10.33", ["renderer[fast]"]),
                    package("renderer", "1.0"),
                    package("opencv-contrib-python", "4.10.0.84")]

        with self.assertRaisesRegex(ValueError, "extra.*fast|fast.*extra"):
            validate_candidate_closure(manifest, "mediapipe", TARGET)

    def test_rejects_two_opencv_distributions_in_one_environment(self):
        manifest = [
            package("mediapipe", "0.10.33"),
            package("opencv-contrib-python", "4.10.0.84"),
            package("opencv-python-headless", "4.10.0.84"),
        ]

        with self.assertRaisesRegex(ValueError, "OpenCV|opencv"):
            validate_candidate_closure(manifest, "mediapipe", TARGET)

    def test_rejects_yanked_or_incompatible_wheel_metadata(self):
        manifest_entry = {
            "name": "opencv-contrib-python",
            "version": "4.10.0.84",
            "filename": "opencv_contrib_python-4.10.0.84-cp37-abi3-win_amd64.whl",
            "size": 45541421,
            "sha256": "47ec3160dae75f70e099b286d1a2e086d20dac8b06e759f60eaf867e6bdecba7",
        }
        wheel_record = {
            "filename": manifest_entry["filename"],
            "packagetype": "bdist_wheel",
            "size": manifest_entry["size"],
            "digests": {"sha256": manifest_entry["sha256"]},
            "yanked": False,
            "requires_python": ">=3.6",
        }

        self.assertTrue(validate_wheel_record(manifest_entry, wheel_record, TARGET))
        with self.assertRaisesRegex(ValueError, "yanked"):
            validate_wheel_record(manifest_entry, {**wheel_record, "yanked": True}, TARGET)
        with self.assertRaisesRegex(ValueError, "compatible|wheel|tag"):
            validate_wheel_record(manifest_entry, {
                **wheel_record,
                "filename": "opencv_contrib_python-4.10.0.84-cp37-abi3-win32.whl",
            }, TARGET)


if __name__ == "__main__":
    unittest.main()
