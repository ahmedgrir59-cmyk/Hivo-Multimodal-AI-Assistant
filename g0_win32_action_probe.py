"""G0-only, reversible Win32 action probe for a window owned by this process.

Creates one small non-activating tool window, changes only its caption with
SetWindowTextW(hwnd, ...), verifies the change and restoration, then destroys
only that window. It sends no keyboard/mouse input and never targets another
process or the foreground window.
"""

import ctypes
import json
import os
import sys
from ctypes import wintypes


if sys.platform != "win32":
    raise SystemExit("BLOCKED: this probe requires Windows")

sys.stdout.reconfigure(encoding="utf-8")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(
    LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)


class WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", ctypes.c_void_p),
        ("hCursor", ctypes.c_void_p),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]


user32.DefWindowProcW.argtypes = [
    wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
]
user32.DefWindowProcW.restype = LRESULT
user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
user32.RegisterClassW.restype = wintypes.ATOM
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
    wintypes.DWORD,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.HWND,
    wintypes.HMENU,
    wintypes.HINSTANCE,
    ctypes.c_void_p,
]
user32.CreateWindowExW.restype = wintypes.HWND
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.ShowWindow.restype = wintypes.BOOL
user32.UpdateWindow.argtypes = [wintypes.HWND]
user32.UpdateWindow.restype = wintypes.BOOL
user32.GetWindowThreadProcessId.argtypes = [
    wintypes.HWND, ctypes.POINTER(wintypes.DWORD)
]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.SetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPCWSTR]
user32.SetWindowTextW.restype = wintypes.BOOL
user32.GetForegroundWindow.restype = wintypes.HWND
user32.IsWindow.argtypes = [wintypes.HWND]
user32.IsWindow.restype = wintypes.BOOL
user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.DestroyWindow.restype = wintypes.BOOL
user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
user32.UnregisterClassW.restype = wintypes.BOOL
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE


def window_text(hwnd):
    length = user32.GetWindowTextLengthW(hwnd)
    buffer = ctypes.create_unicode_buffer(length + 2)
    user32.GetWindowTextW(hwnd, buffer, len(buffer))
    return buffer.value


def owner_pid(hwnd):
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    process_id = os.getpid()
    class_name = f"CodexG0OwnedWindow_{process_id}"
    initial_title = "G0 owned test window"
    marker_title = "G0 reversible marker"
    instance = kernel32.GetModuleHandleW(None)
    hwnd = None
    registered = False
    foreground_before = user32.GetForegroundWindow()
    result = {"owner_pid": process_id}

    # Keep callback alive until after the window and class are destroyed.
    @WNDPROC
    def wndproc(window, message, wparam, lparam):
        if message == 0x0021:  # WM_MOUSEACTIVATE: never take activation on click.
            return 3  # MA_NOACTIVATE
        return user32.DefWindowProcW(window, message, wparam, lparam)

    wc = WNDCLASSW()
    wc.lpfnWndProc = wndproc
    wc.hInstance = instance
    wc.lpszClassName = class_name

    try:
        atom = user32.RegisterClassW(ctypes.byref(wc))
        check(bool(atom), f"RegisterClassW failed: {ctypes.get_last_error()}")
        registered = True

        # WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW. Show with SW_SHOWNOACTIVATE.
        hwnd = user32.CreateWindowExW(
            0x08000000 | 0x00000080,
            class_name,
            initial_title,
            0x00C00000 | 0x00080000,  # WS_CAPTION | WS_SYSMENU; initially hidden.
            60,
            60,
            360,
            110,
            None,
            None,
            instance,
            None,
        )
        check(bool(hwnd), f"CreateWindowExW failed: {ctypes.get_last_error()}")
        result["hwnd"] = int(hwnd)
        check(owner_pid(hwnd) == process_id, "window PID does not match this process")
        check(window_text(hwnd) == initial_title, "initial caption mismatch")

        user32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE
        user32.UpdateWindow(hwnd)
        check(
            user32.GetForegroundWindow() == foreground_before,
            "foreground window changed; stopping without targeting it",
        )

        # The only action: change the title of our verified, process-owned HWND.
        check(bool(user32.SetWindowTextW(hwnd, marker_title)), "SetWindowTextW failed")
        changed_title = window_text(hwnd)
        check(changed_title == marker_title, "marker caption did not verify")
        check(
            user32.GetForegroundWindow() == foreground_before,
            "foreground window changed during marker action",
        )

        check(bool(user32.SetWindowTextW(hwnd, initial_title)), "caption restore failed")
        restored_title = window_text(hwnd)
        check(restored_title == initial_title, "restored caption did not verify")
        check(
            user32.GetForegroundWindow() == foreground_before,
            "foreground window changed during restore",
        )

        result.update(
            status="PASS",
            initial=initial_title,
            changed=changed_title,
            restored=restored_title,
            foreground_unchanged=True,
            action="SetWindowTextW on this process-owned HWND only",
            global_keyboard_mouse_input=False,
        )
    except Exception as exc:
        result.update(status="BLOCKED", error=str(exc))
    finally:
        if hwnd and user32.IsWindow(hwnd) and owner_pid(hwnd) == process_id:
            result["destroyed_owned_window"] = bool(user32.DestroyWindow(hwnd))
            result["window_closed"] = not bool(user32.IsWindow(hwnd))
        else:
            result["destroyed_owned_window"] = False
            result["window_closed"] = not bool(hwnd)
        if registered:
            user32.UnregisterClassW(class_name, instance)

    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("status") == "PASS" and result.get("window_closed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
