import hashlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from multimodal_assistant import mediapipe_fixture_smoke
from multimodal_assistant.mediapipe_fixture_smoke import run_fixture_smoke


def finite_hand(offset=0.0):
    return tuple(SimpleNamespace(x=(i / 20) + offset, y=0.5) for i in range(21))


class FixtureSmokeTests(unittest.TestCase):
    def setUp(self):
        # All file boundaries are mocked: this suite does not create fixture,
        # model, or temporary files and can run from a read-only checkout.
        self.root = (Path.cwd() / "__unwritten_fixture_smoke_root__").resolve()
        self.fixture_dir = self.root / "testdata" / "mediapipe"
        self.fixture = self.fixture_dir / "fixture.jpg"
        self.model_path = self.root / "models-mediapipe" / "hand_landmarker.task"
        self.model_bytes = b"verified model test bytes"
        digest = hashlib.sha256(self.model_bytes).hexdigest()
        self.pin_patch = patch.object(mediapipe_fixture_smoke, "_PINNED_MODEL_SHA256", digest)
        self.pin_patch.start()
        self.addCleanup(self.pin_patch.stop)
        self.isfile_patch = patch.object(Path, "is_file", autospec=True, side_effect=self._is_file)
        self.isfile_patch.start()
        self.addCleanup(self.isfile_patch.stop)
        self.stat_patch = patch.object(Path, "stat", autospec=True, side_effect=self._stat)
        self.stat_mock = self.stat_patch.start()
        self.addCleanup(self.stat_patch.stop)
        self.read_patch = patch.object(Path, "read_bytes", autospec=True, side_effect=self._read_bytes)
        self.read_patch.start()
        self.addCleanup(self.read_patch.stop)
        self.image = SimpleNamespace(shape=(240, 320, 3))
        self.cv2 = SimpleNamespace(imread=Mock(return_value=self.image), IMREAD_COLOR=1)

    def _is_file(self, path):
        return path in (self.fixture, self.model_path)

    def _stat(self, path, *args, **kwargs):
        if path == self.fixture:
            return SimpleNamespace(st_size=13)
        if path == self.model_path:
            return SimpleNamespace(st_size=mediapipe_fixture_smoke._PINNED_MODEL_SIZE)
        raise FileNotFoundError(path)

    def _read_bytes(self, path):
        if path == self.model_path:
            return self.model_bytes
        raise AssertionError("only the pinned model boundary may be read")

    def factory(self, results):
        provider = Mock()
        provider.detect.side_effect = results
        return provider

    def run_with(self, provider, expected=1):
        return run_fixture_smoke(
            self.fixture, expected, project_root=self.root, cv2_module=self.cv2,
            provider_factory=lambda model: provider,
        )

    def test_explicit_positive_fixture_uses_two_increasing_times_and_checks_all_21_points(self):
        hand = finite_hand()
        provider = self.factory([(hand,), (hand,)])
        report = self.run_with(provider)
        self.assertEqual(report.hand_counts, (1, 1))
        self.assertEqual(report.landmark_counts, (21, 21))
        self.assertGreater(report.timestamps[1], report.timestamps[0])
        self.assertEqual(provider.detect.call_count, 2)
        self.assertEqual(provider.close.call_count, 1)
        self.assertEqual(provider.detect.call_args_list[0].args[0], self.image)
        self.assertEqual(provider.detect.call_args_list[1].args[0], self.image)
        self.assertEqual(provider.detect.call_args_list[0].args[1], report.timestamps[0])
        self.assertEqual(provider.detect.call_args_list[1].args[1], report.timestamps[1])
        self.cv2.imread.assert_called_once_with(str(self.fixture), 1)

    def test_second_positive_frame_with_invalid_landmark_fails_and_closes_provider(self):
        bad_hand = list(finite_hand())
        bad_hand[20] = SimpleNamespace(x=float("nan"), y=0.5)
        provider = self.factory([(finite_hand(),), (tuple(bad_hand),)])
        with self.assertRaisesRegex(ValueError, "each positive frame"):
            self.run_with(provider)
        provider.close.assert_called_once()

    def test_explicit_blank_negative_fixture_is_checked(self):
        report = self.run_with(self.factory([(), ()]), expected=0)
        self.assertEqual(report.hand_counts, (0, 0))
        self.assertEqual(report.landmark_counts, (0, 0))
        self.assertEqual(report.outcome, "blank_negative_no_hands")

    def test_two_hand_result_is_reported_without_claiming_downstream_fail_closed(self):
        provider = self.factory([(finite_hand(), finite_hand(0.01)),
                                 (finite_hand(), finite_hand(0.01))])
        report = self.run_with(provider, expected=2)
        self.assertEqual(report.hand_counts, (2, 2))
        self.assertEqual(report.outcome, "two_hands_observed_no_dispatch")
        self.assertEqual(provider.close.call_count, 1)

    def test_missing_fixture_and_fixture_outside_project_test_folder_are_rejected(self):
        provider_factory = Mock()
        with self.assertRaisesRegex(ValueError, "inside project"):
            run_fixture_smoke(
                self.root / "private.jpg", 1, project_root=self.root,
                cv2_module=self.cv2, provider_factory=provider_factory,
            )
        missing = self.fixture_dir / "missing.jpg"
        with self.assertRaises(FileNotFoundError):
            run_fixture_smoke(
                missing, 1, project_root=self.root, cv2_module=self.cv2,
                provider_factory=provider_factory,
            )
        provider_factory.assert_not_called()

    def test_malformed_image_and_bad_landmarks_fail_closed(self):
        self.cv2.imread.return_value = None
        provider_factory = Mock()
        with self.assertRaisesRegex(ValueError, "cannot decode"):
            run_fixture_smoke(
                self.fixture, 1, project_root=self.root, cv2_module=self.cv2,
                provider_factory=provider_factory,
            )
        provider_factory.assert_not_called()
        self.cv2.imread.return_value = self.image
        provider = self.factory([(finite_hand()[:-1],), (finite_hand()[:-1],)])
        with self.assertRaisesRegex(ValueError, "each positive frame"):
            self.run_with(provider)
        provider.close.assert_called_once()

    def test_invalid_expected_count_and_wrong_model_hash_fail_before_provider_open(self):
        provider_factory = Mock()
        for invalid in (3, 1.0, True):
            with self.assertRaisesRegex(ValueError, "0, 1, or 2"):
                run_fixture_smoke(
                    self.fixture, invalid, project_root=self.root, cv2_module=self.cv2,
                    provider_factory=provider_factory,
                )
        original_model_size = mediapipe_fixture_smoke._PINNED_MODEL_SIZE

        def wrong_model_size(path, *args, **kwargs):
            if path == self.model_path:
                return SimpleNamespace(st_size=original_model_size - 1)
            return SimpleNamespace(st_size=13)

        old_stat_side_effect = self.stat_mock.side_effect
        self.stat_mock.side_effect = wrong_model_size
        try:
            with self.assertRaisesRegex(ValueError, "model size"):
                run_fixture_smoke(
                    self.fixture, 1, project_root=self.root, cv2_module=self.cv2,
                    provider_factory=provider_factory,
                )
        finally:
            self.stat_mock.side_effect = old_stat_side_effect
        with patch.object(mediapipe_fixture_smoke, "_PINNED_MODEL_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                run_fixture_smoke(
                    self.fixture, 1, project_root=self.root, cv2_module=self.cv2,
                    provider_factory=provider_factory,
                )
        provider_factory.assert_not_called()

    def test_resolved_fixture_directory_and_model_cannot_escape_project(self):
        original_resolve = Path.resolve
        outside = self.root.parent / "outside-project"

        def fixture_escape(path, *args, **kwargs):
            if path == self.root / "testdata" / "mediapipe":
                return outside
            return original_resolve(path, *args, **kwargs)

        with patch.object(Path, "resolve", autospec=True, side_effect=fixture_escape):
            with self.assertRaisesRegex(ValueError, "resolved testdata"):
                run_fixture_smoke(
                    self.fixture, 1, project_root=self.root, cv2_module=self.cv2,
                    provider_factory=Mock(),
                )

        def model_escape(path, *args, **kwargs):
            if path == self.root / "models-mediapipe" / "hand_landmarker.task":
                return outside / "hand_landmarker.task"
            return original_resolve(path, *args, **kwargs)

        with patch.object(Path, "resolve", autospec=True, side_effect=model_escape):
            with self.assertRaisesRegex(ValueError, "resolved pinned model"):
                run_fixture_smoke(
                    self.fixture, 1, project_root=self.root, cv2_module=self.cv2,
                    provider_factory=Mock(),
                )


if __name__ == "__main__":
    unittest.main()
