import importlib.metadata
from pathlib import Path
import sys
import unittest

from multimodal_assistant.desktop_app import _enable_local_vosk_overlay


class DesktopRuntimeOverlayTests(unittest.TestCase):
    def test_local_vosk_fallback_does_not_expose_second_opencv_distribution(self):
        before = tuple(sys.path)
        _enable_local_vosk_overlay()
        import cv2
        import vosk

        self.assertEqual(tuple(sys.path), before)
        packages = [
            d for d in importlib.metadata.distributions()
            if d.metadata.get("Name", "").lower().startswith("opencv")
        ]
        self.assertEqual(len(packages), 1)
        self.assertIn(".venv", str(Path(vosk.__file__).resolve()).lower())
        self.assertIn("cv2", str(Path(cv2.__file__).resolve()).lower())


if __name__ == "__main__":
    unittest.main()
