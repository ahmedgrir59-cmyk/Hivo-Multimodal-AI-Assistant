"""Opt-in native Win32 smoke test for the T02 command route.

Run with MM_ASSISTANT_RUN_NATIVE_WIN32_TESTS=1. The test window stays hidden
and non-activating; it is created and destroyed on the test's owner thread.
"""

import ctypes
import json
import os
import threading
import time
import unittest
from ctypes import wintypes

from multimodal_assistant.contracts import Command, CommandStatus
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.windows_adapter import TEST_WINDOW_CLASS_NAME, Win32WindowAdapter


_LRESULT = ctypes.c_ssize_t
_WNDPROC = ctypes.WINFUNCTYPE(
    _LRESULT,
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
)


class _WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HANDLE),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]


@unittest.skipUnless(
    os.name == "nt" and os.environ.get("MM_ASSISTANT_RUN_NATIVE_WIN32_TESTS") == "1",
    "opt-in native Win32 integration test",
)
class NativeWin32RouteTests(unittest.TestCase):
    def test_router_and_adapter_act_only_on_live_owned_test_window(self):
        owner_thread = threading.get_ident()
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.DefWindowProcW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.DefWindowProcW.restype = _LRESULT
        user32.RegisterClassW.argtypes = [ctypes.POINTER(_WNDCLASSW)]
        user32.RegisterClassW.restype = wintypes.ATOM
        user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        user32.UnregisterClassW.restype = wintypes.BOOL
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
            wintypes.LPVOID,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.DestroyWindow.restype = wintypes.BOOL
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD

        def window_proc(hwnd, message, wparam, lparam):
            return user32.DefWindowProcW(hwnd, message, wparam, lparam)

        callback = _WNDPROC(window_proc)
        instance = kernel32.GetModuleHandleW(None)
        window_class = _WNDCLASSW()
        window_class.lpfnWndProc = callback
        window_class.hInstance = instance
        window_class.lpszClassName = TEST_WINDOW_CLASS_NAME
        hwnd = None
        tested_hwnd = 0
        class_registered = False
        foreground_before = user32.GetForegroundWindow()
        observed_titles = []

        def assert_owner_thread():
            self.assertEqual(threading.get_ident(), owner_thread)

        def read_title(window):
            assert_owner_thread()
            length = user32.GetWindowTextLengthW(window)
            buffer = ctypes.create_unicode_buffer(length + 1)
            copied = user32.GetWindowTextW(window, buffer, len(buffer))
            self.assertEqual(copied, length)
            observed_titles.append(buffer.value)
            return buffer.value

        def make_command(command_id, target_id, caption):
            assert_owner_thread()
            return Command(
                command_id=command_id,
                action="set_test_window_caption",
                target_id=target_id,
                issued_at=time.monotonic(),
                caption=caption,
            )

        try:
            assert_owner_thread()
            self.assertNotEqual(user32.RegisterClassW(ctypes.byref(window_class)), 0)
            class_registered = True
            # WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW; keep hidden (never ShowWindow).
            hwnd = user32.CreateWindowExW(
                0x08000000 | 0x00000080,
                TEST_WINDOW_CLASS_NAME,
                "T02 initial caption",
                0x80000000,  # WS_POPUP
                0,
                0,
                120,
                40,
                None,
                None,
                instance,
                None,
            )
            self.assertTrue(hwnd)
            hwnd = int(hwnd)
            tested_hwnd = hwnd
            window_thread_id = user32.GetWindowThreadProcessId(hwnd, None)
            native_current_thread_id = kernel32.GetCurrentThreadId()
            self.assertEqual(window_thread_id, native_current_thread_id)
            self.assertEqual(user32.GetForegroundWindow(), foreground_before)
            self.assertEqual(read_title(hwnd), "T02 initial caption")

            assert_owner_thread()
            adapter = Win32WindowAdapter()
            lease = adapter.register_test_window(hwnd)
            dry_router = CommandRouter(lease, adapter, clock=time.monotonic)
            dry_router.submit(make_command("dry-1", lease.target_id, "must stay dry"))
            assert_owner_thread()
            dry_result = dry_router.process_pending()[0]
            self.assertEqual(dry_result.status, CommandStatus.DRY_RUN)
            self.assertIsNone(dry_result.observed_state)
            self.assertEqual(read_title(hwnd), "T02 initial caption")
            self.assertEqual(user32.GetForegroundWindow(), foreground_before)

            live_router = CommandRouter(lease, adapter, dry_run=False, clock=time.monotonic)
            live_router.submit(make_command("live-1", lease.target_id, "T02 reversible marker"))
            assert_owner_thread()
            live_result = live_router.process_pending()[0]
            self.assertEqual(live_result.status, CommandStatus.SUCCEEDED)
            self.assertIsNone(live_result.observed_state)
            self.assertEqual(read_title(hwnd), "T02 reversible marker")
            self.assertEqual(user32.GetForegroundWindow(), foreground_before)

            live_router.submit(make_command("restore-1", lease.target_id, "T02 initial caption"))
            assert_owner_thread()
            restore_result = live_router.process_pending()[0]
            self.assertEqual(restore_result.status, CommandStatus.SUCCEEDED)
            self.assertEqual(read_title(hwnd), "T02 initial caption")
            self.assertEqual(user32.GetForegroundWindow(), foreground_before)

            assert_owner_thread()
            live_router.emergency_disable()
            after_disable = live_router.submit(
                make_command("disabled-1", lease.target_id, "must not execute")
            )
            self.assertEqual(after_disable.status, CommandStatus.DISABLED)
            self.assertEqual(live_router.process_pending(), [])
            self.assertEqual(read_title(hwnd), "T02 initial caption")
            self.assertEqual(user32.GetForegroundWindow(), foreground_before)

            assert_owner_thread()
            self.assertTrue(user32.DestroyWindow(hwnd))
            self.assertFalse(user32.IsWindow(hwnd))
            hwnd = None
            closed_router = CommandRouter(lease, adapter, dry_run=False, clock=time.monotonic)
            closed_router.submit(make_command("closed-1", lease.target_id, "must reject closed lease"))
            closed_result = closed_router.process_pending()[0]
            self.assertEqual(closed_result.status, CommandStatus.FAILED)
            self.assertEqual(closed_result.reason, "window-validation-or-operation-failed")
            self.assertEqual(user32.GetForegroundWindow(), foreground_before)
            print(
                "WIN32_INTEGRATION "
                + json.dumps(
                    {
                        "pid": os.getpid(),
                        "hwnd": tested_hwnd,
                        "python_owner_thread_id": owner_thread,
                        "native_owner_thread_id": native_current_thread_id,
                        "hwnd_owner_thread_id": window_thread_id,
                        "titles_read_in_order": observed_titles,
                        "foreground_unchanged": True,
                        "disabled_submit_status": after_disable.status.value,
                        "closed_hwnd_rejected": closed_result.status == CommandStatus.FAILED,
                        "close_reason": closed_result.reason,
                    },
                    ensure_ascii=False,
                )
            )
        finally:
            assert_owner_thread()
            if hwnd:
                self.assertTrue(user32.DestroyWindow(hwnd))
            self.assertEqual(user32.GetForegroundWindow(), foreground_before)
            if class_registered:
                self.assertTrue(user32.UnregisterClassW(TEST_WINDOW_CLASS_NAME, instance))


if __name__ == "__main__":
    unittest.main()
