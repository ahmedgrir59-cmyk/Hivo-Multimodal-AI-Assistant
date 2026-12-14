"""Windows desktop adapter: foreground-bound, allowlisted, no shell."""
from __future__ import annotations
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import time
import ctypes as C
from ctypes import wintypes as W
from .desktop_control import DesktopResult, APPS

EXE_NAMES = {
    "notepad": "notepad.exe", "calculator": "calculatorapp.exe",
    "explorer": "explorer.exe", "chrome": "chrome.exe", "edge": "msedge.exe",
    "powerpoint": "powerpnt.exe", "vlc": "vlc.exe",
}
# Fixed-width Windows ABI fields; pointer-sized extra info.
class _MouseInput(C.Structure):
    _fields_ = [("dx", C.c_int32), ("dy", C.c_int32), ("data", C.c_uint32),
                ("flags", C.c_uint32), ("time", C.c_uint32), ("extra", C.c_size_t)]

class _KeyInput(C.Structure):
    _fields_ = [("vk", C.c_uint16), ("scan", C.c_uint16), ("flags", C.c_uint32),
                ("time", C.c_uint32), ("extra", C.c_size_t)]

class _HardwareInput(C.Structure):
    _fields_ = [("message", C.c_uint32), ("low", C.c_uint16), ("high", C.c_uint16)]

class _InputValue(C.Union):
    _fields_ = [("mouse", _MouseInput), ("key", _KeyInput), ("hardware", _HardwareInput)]

class _Input(C.Structure):
    _fields_ = [("kind", C.c_uint32), ("value", _InputValue)]

def _key(vk, up=False):
    result = _Input()
    result.kind = 1
    result.value.key = _KeyInput(vk, 0, (2 if up else 0) | (1 if vk in (0x21,0x22,0x25,0x27) else 0), 0, 0)
    return result

def _mouse(flags, data=0):
    result = _Input()
    result.kind = 0
    result.value.mouse = _MouseInput(0, 0, data & 0xffffffff, flags, 0, 0)
    return result

def configure_dpi():
    """Request per-monitor-v2 DPI awareness for this process before creating Tk."""
    if os.name != "nt":
        return False
    try:
        user=C.WinDLL("user32",use_last_error=True)
        fn=user.SetProcessDpiAwarenessContext
        fn.argtypes=[C.c_void_p]; fn.restype=W.BOOL
        return bool(fn(C.c_void_p(-4)))
    except (AttributeError,OSError):
        return False

@dataclass(frozen=True)
class Window:
    hwnd: int
    pid: int
    app: str

class NativeDesktop:
    def __init__(self):
        self.available = os.name == "nt"
        self._observation = None
        self._media_job = None
        if not self.available:
            return
        from .approved_apps import ApprovedApps, local_registry_path
        self.approved_apps = ApprovedApps(local_registry_path())
        self.u = C.WinDLL("user32", use_last_error=True)
        self.k = C.WinDLL("kernel32", use_last_error=True)
        # Process DPI awareness must be set before creating Tk; see configure_dpi().
        # HWND/PID identity and hit-testing remain mandatory.
        self.u.GetForegroundWindow.restype = W.HWND
        self.u.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
        self.u.GetWindowThreadProcessId.restype = W.DWORD
        self.k.OpenProcess.argtypes = [W.DWORD,W.BOOL,W.DWORD]
        self.k.OpenProcess.restype = W.HANDLE
        self.k.QueryFullProcessImageNameW.argtypes = [W.HANDLE,W.DWORD,W.LPWSTR,C.POINTER(W.DWORD)]
        self.k.QueryFullProcessImageNameW.restype = W.BOOL
        self.k.CloseHandle.argtypes = [W.HANDLE]
        self.u.GetClientRect.argtypes = [W.HWND,C.POINTER(W.RECT)]
        self.u.ClientToScreen.argtypes = [W.HWND,C.POINTER(W.POINT)]
        self.u.GetCursorPos.argtypes = [C.POINTER(W.POINT)]
        self.u.SetCursorPos.argtypes = [C.c_int,C.c_int]
        self.u.WindowFromPoint.argtypes = [W.POINT]
        self.u.WindowFromPoint.restype = W.HWND
        self.u.GetAncestor.argtypes = [W.HWND,W.UINT]
        self.u.GetAncestor.restype = W.HWND
        self.u.GetWindowTextLengthW.argtypes = [W.HWND]
        self.u.IsWindow.argtypes = [W.HWND]
        self.u.IsWindow.restype = W.BOOL
        self.u.IsWindowVisible.argtypes = [W.HWND]
        self.u.IsWindowVisible.restype = W.BOOL
        self.u.SetForegroundWindow.argtypes = [W.HWND]
        self.u.ShowWindow.argtypes = [W.HWND,C.c_int]
        self.u.IsIconic.argtypes = [W.HWND]
        self.u.PostMessageW.argtypes = [W.HWND,W.UINT,W.WPARAM,W.LPARAM]
        self.u.PostMessageW.restype = W.BOOL
        self.u.GetAsyncKeyState.argtypes = [C.c_int]
        self.u.GetAsyncKeyState.restype = C.c_short
        self.u.SendInput.argtypes = [W.UINT, C.POINTER(_Input), C.c_int]
        self.u.SendInput.restype = W.UINT

    def _window(self, hwnd):
        if not self.available or not hwnd:
            return None
        pid = W.DWORD()
        self.u.GetWindowThreadProcessId(hwnd,C.byref(pid))
        if not pid.value or pid.value == os.getpid():
            return None
        handle = self.k.OpenProcess(0x1000,False,pid.value)
        if not handle:
            return None
        try:
            buf = C.create_unicode_buffer(32768)
            n = W.DWORD(len(buf))
            if not self.k.QueryFullProcessImageNameW(handle,0,buf,C.byref(n)):
                return None
            exe = Path(buf.value).name.lower()
            app = next((key for key,val in EXE_NAMES.items() if val==exe),None)
            if exe=="calc.exe": app="calculator"
            return Window(int(hwnd),pid.value,app) if app else None
        finally:
            self.k.CloseHandle(handle)

    def active(self):
        return self._window(self.u.GetForegroundWindow()) if self.available else None

    def emergency_pressed(self):
        return self.available and all(self.u.GetAsyncKeyState(v)&0x8000 for v in (0x11,0x12,0x1B))

    def windows(self):
        result=[]
        callback_type=C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
        @callback_type
        def visit(hwnd,_):
            if self.u.IsWindowVisible(hwnd) and self.u.GetWindowTextLengthW(hwnd)>0:
                win=self._window(hwnd)
                if win and win not in result: result.append(win)
            return True
        self.u.EnumWindows.argtypes=[callback_type,W.LPARAM]
        self.u.EnumWindows(visit,0)
        return result

    def _focus(self,win):
        if self._window(win.hwnd)!=win:
            return DesktopResult("rejected","window-no-longer-valid")
        if self.u.IsIconic(win.hwnd): self.u.ShowWindow(win.hwnd,9)
        self.u.SetForegroundWindow(win.hwnd)
        if self.active()==win:
            return DesktopResult("succeeded","foreground-verified")
        return DesktopResult("failed","windows-denied-focus")

    @staticmethod
    def _path(app):
        if app not in APPS: return None
        win=Path(os.environ.get("SystemRoot",r"C:\Windows"))
        if app in ("notepad","calculator","explorer"):
            path=win/({"notepad":"System32/notepad.exe","calculator":"System32/calc.exe","explorer":"explorer.exe"}[app])
            return path if path.is_file() else None
        relative={
            "chrome": ["Google/Chrome/Application/chrome.exe"],
            "edge": ["Microsoft/Edge/Application/msedge.exe"],
            "powerpoint": ["Microsoft Office/root/Office16/POWERPNT.EXE","Microsoft Office/Office16/POWERPNT.EXE"],
            "vlc": ["VideoLAN/VLC/vlc.exe"],
        }[app]
        for key in ("ProgramFiles","ProgramFiles(x86)","LOCALAPPDATA"):
            root=os.environ.get(key)
            if root:
                for rel in relative:
                    path=Path(root)/rel
                    if path.is_file(): return path
        return None

    def _bounds(self,win):
        r=W.RECT()
        if not self.u.GetClientRect(win.hwnd,C.byref(r)): return None
        p=W.POINT(0,0)
        if not self.u.ClientToScreen(win.hwnd,C.byref(p)): return None
        if r.right-r.left<10 or r.bottom-r.top<10: return None
        return p.x,p.y,r.right-r.left,r.bottom-r.top

    def _cursor(self):
        p=W.POINT()
        return (p.x,p.y) if self.u.GetCursorPos(C.byref(p)) else None

    def cursor_position(self):
        return self._cursor() if self.available else None

    def _point_owned(self,win,x,y):
        hit=self.u.WindowFromPoint(W.POINT(x,y))
        return bool(hit and self.u.GetAncestor(hit,2)==win.hwnd)

    def _send(self, events):
        packet = (_Input * len(events))(*events)
        return int(self.u.SendInput(len(packet), packet, C.sizeof(_Input)))

    def _keys(self,win,*keys):
        if self.active()!=win: return DesktopResult("rejected","foreground-changed")
        if any(self.u.GetAsyncKeyState(v)&0x8000 for v in (0x11,0x12,0x10,0x5B,0x5C)):
            return DesktopResult("rejected","release-modifier-keys-first")
        if any(self.u.GetAsyncKeyState(v)&0x8000 for v in keys):
            return DesktopResult("rejected","release-action-keys-first")
        events = [_key(v) for v in keys] + [_key(v, True) for v in reversed(keys)]
        count = self._send(events)
        if count != len(events):
            # Only release keys known to have been injected, not physical keys.
            held = list(keys[:min(count, len(keys))])
            for _ in range(max(0, count-len(keys))):
                if held: held.pop()
            if held:
                self._send([_key(v, True) for v in reversed(held)])
            return DesktopResult("failed","keyboard-injection-incomplete; effect-unknown")
        return DesktopResult("sent","shortcut-sent; app-effect-unverified")

    def media_available(self):
        # Requires explicitly approved optional UIA runtime; no package install.
        if not self.available or os.name!='nt' or os.environ.get('HIVO_VLC_UIA')!='1':return False
        import importlib.util
        try:return importlib.util.find_spec('pywinauto') is not None and self._path('vlc') is not None
        except (ImportError,ValueError,OSError):return False

    def cancel_observation(self):
        # Never kill an app launched by the user. Stop only our optional child.
        self._observation = None
        job=getattr(self,'_media_job',None)
        if job is not None:
            job.cancel()
            if not job.finished.is_set():return False
            self._media_job=None
        return True

    def _visible_window_for_pid(self, pid):
        found = False
        callback_type=C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
        @callback_type
        def visit(hwnd,_):
            nonlocal found
            owner=W.DWORD()
            self.u.GetWindowThreadProcessId(hwnd,C.byref(owner))
            if owner.value==pid and self.u.IsWindowVisible(hwnd) and self.u.GetWindowTextLengthW(hwnd)>0:
                found=True
                return False
            return True
        self.u.EnumWindows.argtypes=[callback_type,W.LPARAM]
        self.u.EnumWindows(visit,0)
        return found

    def _original_window_absent(self, target):
        if not self.u.IsWindow(target.hwnd):
            return True
        owner=W.DWORD()
        thread=self.u.GetWindowThreadProcessId(target.hwnd,C.byref(owner))
        return bool(thread and owner.value and owner.value!=target.pid)

    def _observe(self, kind, identity):
        now=time.monotonic()
        self._observation=(kind,identity,now+5,now+.2)

    def poll_observation(self):
        """Read-only bounded observation; never repeats the desktop action.

        A launched process must still be alive and own a visible titled window.
        A destroyed close target verifies only window disappearance, not saving.
        Unknown or delegated launch effects are not upgraded to success.
        """
        job=getattr(self,'_media_job',None)
        if job is not None:
            if self.emergency_pressed() or self.active()!=job.target:job.cancel()
            if not job.finished.is_set():return None
            self._media_job=None
            if job.cancelled.is_set():return DesktopResult('unverified','vlc-control-cancelled; effect-unknown')
            if job.result in ('observed','already-observed'):
                return DesktopResult('observed','vlc-control-indicates-'+job.desired)
            if job.result in ('state-unavailable','target-changed'):
                return DesktopResult('rejected','vlc-'+job.result+'; no action')
            return DesktopResult('unverified','vlc-effect-unknown; no retry')
        item=self._observation
        if item is None or not self.available:
            return None
        kind,identity,deadline,next_poll=item
        now=time.monotonic()
        if now>=deadline:
            self.cancel_observation()
            return DesktopResult('unverified',kind+'-effect-not-observed-before-timeout')
        if now<next_poll:
            return None
        if self.emergency_pressed():
            self.cancel_observation()
            return None
        try:
            if kind=='launch':
                verified=(identity.poll() is None and self._visible_window_for_pid(identity.pid) and identity.poll() is None)
                message='launched-process-visible-window-observed'
            elif kind=='close':
                verified=self._original_window_absent(identity)
                message='original-window-absent; save-state-unverified'
            else:
                self.cancel_observation()
                return None
        except (OSError, ValueError, AttributeError):
            verified=False
        if verified:
            self.cancel_observation()
            return DesktopResult('observed',message)
        self._observation=(kind,identity,deadline,now+.25)
        return None

    def execute(self,action,target):
        if self.cancel_observation() is False:return DesktopResult("busy","prior-vlc-control-releasing; retry")
        if not self.available: return DesktopResult("rejected","Windows-only")
        if self.emergency_pressed():
            return DesktopResult("rejected","emergency-key-held")
        name,value=action.name,action.value
        if name in ("zoom","page","context") and (type(value) is not int or value not in (-1,1)):
            return DesktopResult("rejected","invalid-action-value")
        if name=="scroll" and (type(value) is not int or not -10<=value<=10 or value==0):
            return DesktopResult("rejected","invalid-scroll-value")
        if name=="grid" and (type(value) is not int or not 1<=value<=9):
            return DesktopResult("rejected","invalid-grid-value")
        if name=="move":
            import math
            if not isinstance(value,tuple) or len(value)!=2 or not all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 for v in value):
                return DesktopResult("rejected","invalid-move-value")
        if name=="relative" and (not isinstance(value,tuple) or value not in ((1,0),(-1,0),(0,1),(0,-1))):
            return DesktopResult("rejected","invalid-relative-value")
        if name == "open_registered":
            from .approved_apps import LaunchApproval
            if not isinstance(value,LaunchApproval):
                return DesktopResult("rejected", "approved-launch-token-required")
            path = self.approved_apps.executable(value.name,approval=value)
            if path is None:
                return DesktopResult("rejected", "approved-app-missing-changed-or-revoked")
            if self.emergency_pressed():
                return DesktopResult("rejected", "emergency-key-held")
            process=subprocess.Popen([str(path)],shell=False,cwd=str(path.parent))
            self._observe('launch',process)
            return DesktopResult("sent", "approved-launch-requested; window-not-yet-verified")
        if name in ("open","focus","switch"):
            if name=="switch":
                wins=self.windows()
                current=self.active()
                others=[w for w in wins if w!=current]
                return self._focus(others[0]) if others else DesktopResult("rejected","no-other-supported-window")
            if value not in APPS: return DesktopResult("rejected","app-not-allowlisted")
            candidates=[w for w in self.windows() if w.app==value]
            if candidates: return self._focus(candidates[0])
            if name=="focus": return DesktopResult("rejected","app-not-open")
            path=self._path(value)
            if not path: return DesktopResult("rejected","supported-app-not-installed-at-known-path")
            process=subprocess.Popen([str(path)],shell=False)
            self._observe('launch',process)
            return DesktopResult("sent","launch-requested; window-not-yet-verified")
        if target is None or self.active()!=target:
            return DesktopResult("rejected","foreground-changed")
        if name=="close":
            ok=self.u.PostMessageW(target.hwnd,0x0010,0,0)
            if ok: self._observe('close',target)
            return DesktopResult("sent" if ok else "failed","normal-close-request; unsaved-work-dialog-may-remain")
        if name in ("move","relative","grid","click","scroll","context"):
            if name=="context":
                name="page" if target.app=="powerpoint" else "media" if target.app=="vlc" else "scroll"
                if name=="media": value=None
                if name=="scroll": value*=2
            if name in ("move","relative","grid","click","scroll"):
                bounds=self._bounds(target)
                if bounds is None: return DesktopResult("rejected","window-bounds-unavailable")
                l,t,w,h=bounds
                pos=self._cursor()
                if name in ("move","relative","grid"):
                    if any(self.u.GetAsyncKeyState(v)&0x8000 for v in (1,2,4,5,6)):
                        return DesktopResult("rejected","release-mouse-buttons-first")
                    if name=="move":
                        x,y=l+int(value[0]*(w-1)),t+int(value[1]*(h-1))
                    elif name=="grid":
                        n=value-1
                        x,y=l+int((n%3+.5)*w/3),t+int((n//3+.5)*h/3)
                    else:
                        px,py=pos or (l+w//2,t+h//2)
                        x,y=px+value[0]*max(20,w//10),py+value[1]*max(20,h//10)
                    x,y=max(l,min(l+w-1,x)),max(t,min(t+h-1,y))
                    if not self._point_owned(target,x,y): return DesktopResult("rejected","point-not-owned-by-target")
                    if self.active()!=target: return DesktopResult("rejected","foreground-changed")
                    if any(self.u.GetAsyncKeyState(v)&0x8000 for v in (1,2,4,5,6)):
                        return DesktopResult("rejected","release-mouse-buttons-first")
                    ok=self.u.SetCursorPos(x,y) and self._cursor()==(x,y)
                    return DesktopResult("succeeded" if ok else "failed","cursor-position-verified" if ok else "cursor-not-verified")
                if pos is None or not self._point_owned(target,*pos):
                    return DesktopResult("rejected","pointer-not-over-supported-window")
                if self.active()!=target or self._cursor()!=pos or not self._point_owned(target,*pos) or any(self.u.GetAsyncKeyState(v)&0x8000 for v in (0x11,0x12,0x10,0x5B,0x5C)):
                    return DesktopResult("rejected","foreground-changed-or-modifier-held")
                if any(self.u.GetAsyncKeyState(v)&0x8000 for v in (1,2,4,5,6)):
                    return DesktopResult("rejected","release-mouse-buttons-first")
                if name=="click":
                    count = self._send([_mouse(2), _mouse(4)])
                    if count == 1:
                        self._send([_mouse(4)])
                    if count != 2:
                        return DesktopResult("failed","mouse-injection-incomplete; effect-unknown")
                elif self._send([_mouse(0x800,-int(value)*120)]) != 1:
                    return DesktopResult("failed","wheel-injection-denied")
                return DesktopResult("sent","input-sent; app-effect-unverified")
        if name=="zoom" and target.app in ("chrome","edge","notepad"):
            return self._keys(target,0x11,0xBB if value>0 else 0xBD)
        if name=="page" and target.app in ("powerpoint","chrome","edge","notepad"):
            return self._keys(target,0x27 if value>0 else 0x25) if target.app=="powerpoint" else self._keys(target,0x22 if value>0 else 0x21)
        if name in ("media_play","media_pause") and target.app=="vlc":
            if not self.media_available():return DesktopResult('rejected','vlc-state-adapter-unavailable')
            path=self._path('vlc')
            if path is None or self.active()!=target or self.emergency_pressed():return DesktopResult('rejected','vlc-target-changed')
            from .media_job import MediaJob
            self._media_job=MediaJob(target,'playing' if name=='media_play' else 'not-playing',path)
            return DesktopResult('sent','vlc-state-control-started; effect-not-yet-observed')
        if name=="media" and target.app=="vlc":
            result = self._keys(target,0x20)
            return DesktopResult(result.kind,"play/pause toggle sent; playback state unverified") if result.kind=="sent" else result
        return DesktopResult("rejected","action-not-supported-in-active-app")
