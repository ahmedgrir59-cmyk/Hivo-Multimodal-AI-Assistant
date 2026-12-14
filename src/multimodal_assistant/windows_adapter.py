"""Windows adapter restricted to setting a title on this process's HWND."""

import os
import threading
import uuid
from typing import Protocol

from .contracts import TargetLease


TEST_WINDOW_CLASS_NAME = "MultimodalAssistant.T02.TestWindow"
_LEASE_PROPERTY_NAME = "MultimodalAssistant.T02.TargetLease"


class Win32Api(Protocol):
    def is_window(self, hwnd: int) -> bool: ...

    def get_owner_pid(self, hwnd: int) -> int: ...

    def get_owner_thread_id(self, hwnd: int) -> int: ...

    def get_current_thread_id(self) -> int: ...

    def set_title(self, hwnd: int, title: str) -> bool: ...

    def is_test_window(self, hwnd: int) -> bool: ...

    def bind_lease(self, hwnd: int, token: str) -> bool: ...

    def has_lease(self, hwnd: int, token: str) -> bool: ...


class _NativeWin32Api:
    def __init__(self) -> None:
        if os.name != "nt":
            raise OSError("native Windows adapter is available only on Windows")
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._wintypes = wintypes
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._user32.IsWindow.argtypes = [wintypes.HWND]
        self._user32.IsWindow.restype = wintypes.BOOL
        self._user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._kernel32.GetCurrentThreadId.argtypes = []
        self._kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        self._user32.SetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPCWSTR]
        self._user32.SetWindowTextW.restype = wintypes.BOOL
        self._user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self._user32.GetClassNameW.restype = ctypes.c_int
        self._user32.SetPropW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.HANDLE]
        self._user32.SetPropW.restype = wintypes.BOOL
        self._user32.GetPropW.argtypes = [wintypes.HWND, wintypes.LPCWSTR]
        self._user32.GetPropW.restype = wintypes.HANDLE

    def is_window(self, hwnd: int) -> bool:
        return bool(self._user32.IsWindow(hwnd))

    def get_owner_pid(self, hwnd: int) -> int:
        owner = self._wintypes.DWORD()
        self._user32.GetWindowThreadProcessId(hwnd, self._ctypes.byref(owner))
        return int(owner.value)

    def get_owner_thread_id(self, hwnd: int) -> int:
        owner = self._wintypes.DWORD()
        thread_id = self._user32.GetWindowThreadProcessId(hwnd, self._ctypes.byref(owner))
        return int(thread_id)

    def get_current_thread_id(self) -> int:
        return int(self._kernel32.GetCurrentThreadId())

    def set_title(self, hwnd: int, title: str) -> bool:
        return bool(self._user32.SetWindowTextW(hwnd, title))

    def is_test_window(self, hwnd: int) -> bool:
        name = self._ctypes.create_unicode_buffer(256)
        length = self._user32.GetClassNameW(hwnd, name, len(name))
        return length > 0 and name.value == TEST_WINDOW_CLASS_NAME

    @staticmethod
    def _token_handle(token: str):
        from ctypes import wintypes

        # UUID-derived non-zero process-local marker stored as an HWND property.
        value = int(token.replace("-", "")[:15], 16) or 1
        return wintypes.HANDLE(value)

    def bind_lease(self, hwnd: int, token: str) -> bool:
        return bool(self._user32.SetPropW(hwnd, _LEASE_PROPERTY_NAME, self._token_handle(token)))

    def has_lease(self, hwnd: int, token: str) -> bool:
        value = self._user32.GetPropW(hwnd, _LEASE_PROPERTY_NAME)
        return int(value or 0) == int(self._token_handle(token).value or 0)


class Win32WindowAdapter:
    def __init__(self, api: Win32Api | None = None) -> None:
        self._api = api if api is not None else _NativeWin32Api()
        self._own_pid = os.getpid()
        self._owner_thread_id = threading.get_ident()
        self._owner_native_thread_id = self._api.get_current_thread_id()
        self._leases: dict[str, TargetLease] = {}

    def register_test_window(self, hwnd: int) -> TargetLease:
        if threading.get_ident() != self._owner_thread_id:
            raise RuntimeError("test HWND must be leased on the adapter's owner thread")
        if self._api.get_owner_thread_id(hwnd) != self._owner_native_thread_id:
            raise ValueError("test HWND belongs to a different native thread")
        if not self._api.is_window(hwnd):
            raise ValueError("test window does not exist")
        if self._api.get_owner_pid(hwnd) != self._own_pid or not self._api.is_test_window(hwnd):
            raise ValueError("HWND is not a window of this process's T02 test class")
        token = uuid.uuid4().hex
        if not self._api.bind_lease(hwnd, token):
            raise ValueError("could not bind target lease to test window")
        target = TargetLease(token, self._own_pid, hwnd)
        self._leases[token] = target
        return target

    def set_test_window_caption(self, target: TargetLease, caption: str) -> bool:
        if threading.get_ident() != self._owner_thread_id:
            return False
        if self._api.get_owner_thread_id(target.hwnd) != self._owner_native_thread_id:
            return False
        if self._leases.get(target.target_id) != target:
            return False
        if target.pid != self._own_pid:
            return False
        if not self._api.is_window(target.hwnd):
            return False
        if self._api.get_owner_pid(target.hwnd) != self._own_pid or not self._api.is_test_window(target.hwnd):
            return False
        if not self._api.has_lease(target.hwnd, target.target_id):
            return False
        return self._api.set_title(target.hwnd, caption)
