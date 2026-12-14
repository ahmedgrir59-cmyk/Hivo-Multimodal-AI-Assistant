"""Headless unit coverage for the optional Tk viewport adapter."""

import os
import threading
import unittest

from multimodal_assistant.contracts import TargetLease
from multimodal_assistant.tk_scroll_demo import TkScrollableTestSurface


class FakeRoot:
    def __init__(self):
        self.idle_updates = 0
        self.destroy_count = 0

    def update_idletasks(self):
        self.idle_updates += 1

    def destroy(self):
        self.destroy_count += 1

    def winfo_rootx(self):
        return 100

    def winfo_rooty(self):
        return 200

    def winfo_width(self):
        return 1000

    def winfo_height(self):
        return 800


class FakeTextWidget:
    def __init__(self):
        self.top_line = 51
        self.max_top_line = 91
        self.scroll_calls = []
        self.zoom = 100
        self.font_sizes = []

    def index(self, _spec):
        return f"{self.top_line}.0"

    def yview_scroll(self, delta, unit):
        self.scroll_calls.append((delta, unit))
        self.top_line = min(self.max_top_line, max(1, self.top_line + delta))

    def zoom_by(self, delta):
        old = self.zoom
        self.zoom = min(160, max(80, self.zoom + delta))
        return self.zoom != old

    def configure(self, **kwargs):
        self.font_sizes.append(kwargs)

    def winfo_rootx(self):
        return 200

    def winfo_rooty(self):
        return 280

    def winfo_width(self):
        return 800

    def winfo_height(self):
        return 640


class FakeFont:
    def __init__(self):
        self.options = {}

    def configure(self, **kwargs):
        self.options.update(kwargs)


def surface_fixture():
    surface = TkScrollableTestSurface.__new__(TkScrollableTestSurface)
    surface._owner_thread_id = threading.get_ident()
    surface._closed = False
    surface._root = FakeRoot()
    surface._text = FakeTextWidget()
    surface._page_lines = 10
    surface._zoom_percent = 100
    surface._base_font_size = 10
    surface._font = FakeFont()
    surface._target = TargetLease("tk-test", os.getpid(), 42)
    return surface


class TkScrollableTestSurfaceTests(unittest.TestCase):
    def test_reports_widget_viewport_and_scrolls_the_widget_position(self):
        surface = surface_fixture()

        before = surface.read_position(surface._target)
        changed = surface.scroll_by(surface._target, 2)
        after = surface.read_position(surface._target)

        self.assertEqual(before, 51)
        self.assertTrue(changed)
        self.assertEqual(surface._text.scroll_calls, [(2, "units")])
        self.assertEqual(after, 53)
        self.assertGreater(surface._root.idle_updates, 0)

    def test_rejects_foreign_lease_and_invalid_scroll_delta(self):
        surface = surface_fixture()
        other = TargetLease("other", os.getpid(), 43)

        self.assertIsNone(surface.read_position(other))
        self.assertFalse(surface.scroll_by(other, 2))
        self.assertFalse(surface.scroll_by(surface._target, True))
        self.assertFalse(surface.scroll_by(surface._target, 11))
        self.assertEqual(surface.read_position(surface._target), 51)

    def test_close_destroys_only_owned_root_on_owner_thread(self):
        surface = surface_fixture()

        self.assertTrue(surface.close())

        self.assertEqual(surface._root.destroy_count, 1)
        self.assertTrue(surface._closed)

    def test_widget_access_from_other_thread_is_rejected(self):
        surface = surface_fixture()
        outcome = []
        worker = threading.Thread(
            target=lambda: self._capture(outcome, lambda: surface.read_position(surface._target))
        )

        worker.start()
        worker.join(timeout=2.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(len(outcome), 1)
        self.assertIsInstance(outcome[0], RuntimeError)
        self.assertEqual(surface._root.idle_updates, 0)

    def test_page_navigation_and_zoom_are_measurable_on_widget_port(self):
        surface = surface_fixture()
        surface._page_lines = 10

        before = surface.read_position(surface._target)
        self.assertTrue(surface.navigate_by(surface._target, 1))
        after_page = surface.read_position(surface._target)
        self.assertEqual((before, after_page), (51, 61))
        self.assertTrue(surface.zoom_by(surface._target, 10))
        self.assertEqual(surface.read_zoom(surface._target), 110)

    def test_target_bounds_are_normalized_and_selection_is_visible(self):
        surface = surface_fixture()
        bounds = surface.normalized_target_bounds()
        self.assertEqual(bounds, (0.1, 0.1, 0.9, 0.9))
        self.assertTrue(surface.set_target_selected(surface._target, True))
        self.assertEqual(surface._text.font_sizes[-1]["highlightthickness"], 2)
        self.assertFalse(surface.set_target_selected(TargetLease("foreign", os.getpid(), 9), True))

    @staticmethod
    def _capture(results, function):
        try:
            results.append(function())
        except Exception as exc:
            results.append(exc)


if __name__ == "__main__":
    unittest.main()
