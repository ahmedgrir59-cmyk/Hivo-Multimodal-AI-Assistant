"""Short visible Tk smoke through the shipped application UI with no devices."""

import json
import time

from multimodal_assistant.desktop_app import AssistantDesktopApp


def main() -> int:
    app = AssistantDesktopApp()
    app.root.update_idletasks()
    app.root.update()
    before = app.surface.read_position(app.surface.target)
    staged = app.controller.submit_text("انزل تحت", source="typed")
    deadline = time.monotonic() + 0.6
    while time.monotonic() < deadline:
        app.root.update()
        time.sleep(0.01)
    after_scroll = app.surface.read_position(app.surface.target)
    stop_result = app.controller.stop()
    late = app.controller.submit_text("اطلع فوق", source="typed")
    app.root.update()
    after_stop = app.surface.read_position(app.surface.target)
    report = {
        "staged": staged.kind,
        "stop": stop_result.message,
        "late_input": late.kind,
        "viewport_before": before,
        "viewport_after_scroll": after_scroll,
        "viewport_after_stop": after_stop,
        "devices_opened": False,
        "scope": "real Tk widget via app controller; no camera/microphone/OS input",
    }
    app.surface.close()
    print(json.dumps(report, ensure_ascii=True, separators=(",", ":")))
    return 0 if before != after_scroll and after_stop == after_scroll and late.kind == "stopped" else 1


if __name__ == "__main__":
    raise SystemExit(main())
