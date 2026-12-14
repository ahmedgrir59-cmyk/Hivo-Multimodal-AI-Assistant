"""Optional visible Tk demo of the synthetic gesture-to-scroll route."""

import json
import os
import threading
import tkinter as tk
from tkinter import font
from tkinter import ttk
from typing import Sequence

from .contracts import CommandStatus, TargetLease
from .gesture_pipeline import (
    CapturedFrame,
    DiagnosticIntentSink,
    FrameReadKind,
    FrameReadResult,
    GestureFramePipeline,
    PipelineStepStatus,
)
from .gesture_router import ScrollIntentCommandSink
from .gestures import GestureIntent, GestureIntentKind, GestureInterpreter, Landmark, ScrollDirection
from .router import CommandRouter


class TkScrollableTestSurface:
    """A real Tk Text viewport whose widget access/close stays on its owner thread."""

    def __init__(self, root: tk.Tk) -> None:
        self._root = root
        self._owner_thread_id = threading.get_ident()
        self._closed = False

        body = ttk.Frame(root, padding=8)
        self.container = body
        body.pack(fill="both", expand=True)
        self._text = tk.Text(body, width=48, height=8, wrap="none", bg="#172435", fg="#DCE7F2", insertbackground="#DCE7F2", relief="flat", padx=14, pady=10)
        self._page_lines = 10
        self._zoom_percent = 100
        self._base_font_size = 10
        self._font = font.Font(root=root, family="Consolas", size=self._base_font_size)
        self._text.configure(font=self._font)
        scrollbar = ttk.Scrollbar(body, orient="vertical", command=self._text.yview)
        self._text.configure(yscrollcommand=scrollbar.set)
        self._text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self._text.insert(
            "end",
            "Application-owned scroll viewport\n"
            + "\n".join(f"Scrollable demo row {row:03d}" for row in range(1, 81))
            + "\n",
        )
        root.update_idletasks()
        self._text.yview_moveto(0.5)
        root.update_idletasks()

        pid = os.getpid()
        hwnd = int(root.winfo_id())
        if hwnd <= 0:
            raise RuntimeError("Tk window did not provide an owned native identity")
        self._target = TargetLease(f"tk-scroll-demo-{pid}-{hwnd}", pid, hwnd)

    @property
    def target(self) -> TargetLease:
        return self._target

    @property
    def owner_thread_id(self) -> int:
        return self._owner_thread_id

    def read_position(self, target: TargetLease) -> int | None:
        self._check_owner_thread()
        if self._closed or target != self._target:
            return None
        self._root.update_idletasks()
        return int(self._text.index("@0,0").split(".", 1)[0])

    def scroll_by(self, target: TargetLease, delta: int) -> bool:
        self._check_owner_thread()
        if self._closed or target != self._target:
            return False
        if (
            not isinstance(delta, int)
            or isinstance(delta, bool)
            or delta == 0
            or not -10 <= delta <= 10
        ):
            return False
        before = self.read_position(target)
        if before is None:
            return False
        self._text.yview_scroll(delta, "units")
        after = self.read_position(target)
        return after is not None and after != before

    def navigate_by(self, target: TargetLease, delta: int) -> bool:
        self._check_owner_thread()
        if self._closed or target != self._target:
            return False
        if not isinstance(delta, int) or isinstance(delta, bool) or delta not in (-1, 1):
            return False
        before = self.read_position(target)
        if before is None:
            return False
        self._text.yview_scroll(delta * self._page_lines, "units")
        after = self.read_position(target)
        return after is not None and after != before

    def zoom_by(self, target: TargetLease, delta: int) -> bool:
        self._check_owner_thread()
        if self._closed or target != self._target:
            return False
        if not isinstance(delta, int) or isinstance(delta, bool) or delta not in (-10, 10):
            return False
        next_zoom = min(160, max(80, self._zoom_percent + delta))
        if next_zoom == self._zoom_percent:
            return False
        self._zoom_percent = next_zoom
        self._font.configure(size=max(8, round(self._base_font_size * next_zoom / 100)))
        self._root.update_idletasks()
        return True

    def read_zoom(self, target: TargetLease) -> int | None:
        self._check_owner_thread()
        if self._closed or target != self._target:
            return None
        return self._zoom_percent

    def normalized_target_bounds(self) -> tuple[float, float, float, float]:
        """Return the widget rectangle normalized to its root window."""
        self._check_owner_thread()
        self._root.update_idletasks()
        root_x, root_y = self._root.winfo_rootx(), self._root.winfo_rooty()
        root_width = max(1, self._root.winfo_width())
        root_height = max(1, self._root.winfo_height())
        left = (self._text.winfo_rootx() - root_x) / root_width
        top = (self._text.winfo_rooty() - root_y) / root_height
        right = left + self._text.winfo_width() / root_width
        bottom = top + self._text.winfo_height() / root_height
        return left, top, min(1.0, right), min(1.0, bottom)

    def set_target_selected(self, target: TargetLease, selected: bool) -> bool:
        self._check_owner_thread()
        if self._closed or target != self._target or not isinstance(selected, bool):
            return False
        self._text.configure(
            highlightthickness=2 if selected else 0,
            highlightbackground="#5EEAD4" if selected else "#1B2735",
            highlightcolor="#5EEAD4" if selected else "#1B2735",
        )
        return True

    def close(self) -> bool:
        self._check_owner_thread()
        if self._closed:
            return False
        self._closed = True
        self._root.destroy()
        return True

    def _check_owner_thread(self) -> None:
        if threading.get_ident() != self._owner_thread_id:
            raise RuntimeError("Tk scroll surface must be accessed on its owner thread")


class _CaptionRejector:
    """The demo routes scrolling only; caption commands are deliberately inert."""

    def set_test_window_caption(self, _target: TargetLease, _caption: str) -> bool:
        return False


class _SyntheticFrameSource:
    def __init__(self, frames: Sequence[tuple[float, str, float]], clock_value: dict[str, float]) -> None:
        self._frames = list(frames)
        self._clock_value = clock_value
        self.closed = False

    def read(self, _timeout_seconds: float) -> FrameReadResult:
        captured_at, pose, wrist_y = self._frames.pop(0)
        self._clock_value["now"] = captured_at
        return FrameReadResult(
            FrameReadKind.FRAME,
            CapturedFrame(captured_at, (pose, wrist_y)),
        )

    def close(self) -> None:
        self.closed = True


class _SyntheticLandmarkProvider:
    def __init__(self) -> None:
        self.closed = False

    def detect(self, frame: object, _captured_at: float) -> Sequence[Sequence[Landmark]]:
        pose, wrist_y = frame  # type: ignore[misc]
        return [_landmarks(pose, wrist_y)]

    def close(self) -> None:
        self.closed = True


def _landmarks(pose: str, wrist_y: float) -> tuple[Landmark, ...]:
    points = [Landmark(0.5, 0.5) for _ in range(21)]
    points[0] = Landmark(0.5, wrist_y)
    extended = {"open": {8, 12, 16, 20}, "scroll": {8, 12}}[pose]
    for pip, tip, x in ((6, 8, 0.45), (10, 12, 0.53), (14, 16, 0.61), (18, 20, 0.69)):
        points[pip] = Landmark(x, wrist_y - 0.20)
        points[tip] = Landmark(x, wrist_y - (0.44 if tip in extended else 0.05))
    points[4] = Landmark(0.93, wrist_y - 0.12)
    return tuple(points)


def run_tk_scroll_demo() -> dict[str, object]:
    """Show one short visible run; all gesture frames and actions are synthetic."""
    root = tk.Tk()
    root.title("Multimodal Assistant — Scroll Route Demo")
    root.geometry("440x280")
    root.resizable(False, False)
    surface = TkScrollableTestSurface(root)
    target = surface.target
    router = CommandRouter(
        target,
        _CaptionRejector(),
        scroll_surface=surface,
        dry_run=False,
        clock=lambda: clock_value["now"],
    )
    scroll_sink = ScrollIntentCommandSink(router, target, step=2)
    clock_value = {"now": 1.0}
    interpreter = GestureInterpreter(scroll_sink, clock=lambda: clock_value["now"])
    frames = [
        (1.00, "open", 0.75),
        (1.05, "scroll", 0.75),
        (1.10, "scroll", 0.61),
        (1.15, "open", 0.75),
        (1.20, "scroll", 0.75),
        (1.25, "scroll", 0.61),
    ]
    source = _SyntheticFrameSource(frames, clock_value)
    provider = _SyntheticLandmarkProvider()
    pipeline = GestureFramePipeline(
        source_factory=lambda: source,
        landmark_provider_factory=lambda: provider,
        interpreter=interpreter,
        diagnostic_sink=DiagnosticIntentSink(),
    )
    report: dict[str, object] = {"demo": "tk-scroll-pipeline-router", "status": "not_run"}
    closed = False

    def stop_and_close() -> None:
        nonlocal closed
        if closed:
            return
        router.emergency_disable()
        resources_closed = pipeline.pause()
        surface_closed = surface.close()
        closed = True
        report["source_closed"] = source.closed
        report["provider_closed"] = provider.closed
        report["pipeline_resources_closed"] = resources_closed
        report["surface_closed_on_owner_thread"] = (
            threading.get_ident() == surface.owner_thread_id and surface_closed
        )

    root.protocol("WM_DELETE_WINDOW", stop_and_close)

    def exercise() -> None:
        if closed:
            return
        try:
            pipeline.resume()
            before = surface.read_position(target)
            first_execution = []
            for _ in range(3):
                if pipeline.process_next() != PipelineStepStatus.FRAME_PROCESSED:
                    raise AssertionError("first synthetic frame group did not process")
                first_execution.extend(router.process_pending())
            after_active_scroll = surface.read_position(target)
            if before is None or after_active_scroll is None or before == after_active_scroll:
                raise AssertionError("active synthetic SCROLL did not move the real Tk viewport")
            if len(first_execution) != 1 or first_execution[0].status != CommandStatus.SUCCEEDED:
                raise AssertionError("active scroll did not complete through CommandRouter")
            if first_execution[0].observed_state != str(after_active_scroll):
                raise AssertionError("router result does not match the widget viewport")

            for _ in range(2):
                if pipeline.process_next() != PipelineStepStatus.FRAME_PROCESSED:
                    raise AssertionError("second synthetic frame group did not process")
                if router.process_pending():
                    raise AssertionError("unexpected command before second scroll trigger")
            if pipeline.process_next() != PipelineStepStatus.FRAME_PROCESSED:
                raise AssertionError("second scroll trigger frame did not process")
            pending_status = scroll_sink.last_result.status if scroll_sink.last_result else None
            if pending_status != CommandStatus.QUEUED:
                raise AssertionError("second scroll was not left queued before stop")

            # Close the command gate first; only then pause/release frame resources.
            router.emergency_disable()
            if not pipeline.pause():
                raise AssertionError("pipeline resources did not close")
            late_result = scroll_sink.emit(
                GestureIntent(GestureIntentKind.SCROLL, 1.30, direction=ScrollDirection.DOWN)
            )
            after_stop = surface.read_position(target)
            if late_result is None or late_result.status != CommandStatus.DISABLED:
                raise AssertionError("late scroll was not rejected after stop")
            if router.process_pending():
                raise AssertionError("pending scroll survived emergency stop")
            if after_stop != after_active_scroll:
                raise AssertionError("Tk viewport changed after emergency stop")

            report.update({
                "status": "passed",
                "initial_viewport_line": before,
                "viewport_after_active_scroll": after_active_scroll,
                "pending_scroll_status": pending_status.value,
                "late_scroll_status": late_result.status.value,
                "viewport_after_stop": after_stop,
                "first_scroll_status": first_execution[0].status.value,
                "first_scroll_observed_state": first_execution[0].observed_state,
                "pending_commands_after_stop": 0,
                "ui_thread_id": surface.owner_thread_id,
                "dispatch": "tk-widget-only-no-os-input",
            })
        except Exception as exc:
            report.update({"status": "failed", "failure_type": type(exc).__name__})
            stop_and_close()
            return
        router.emergency_disable()
        if not pipeline.pause():
            report["status"] = "failed"
            report["failure_type"] = "ResourceCleanupError"
        root.after(1200, stop_and_close)

    root.after(200, exercise)
    root.mainloop()
    return report


def main() -> int:
    result = run_tk_scroll_demo()
    print(json.dumps(result, separators=(",", ":")))
    return 0 if result.get("status") == "passed" and result.get("surface_closed_on_owner_thread") else 1


if __name__ == "__main__":
    raise SystemExit(main())
