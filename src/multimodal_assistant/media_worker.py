"""Optional VLC UI Automation child. Exact target and visible action label only.

No global hotkeys, mouse injection, shell, or retry. A dynamic Play button
indicates not-playing, not a distinction between stopped and paused.
"""
import json
import os
import sys
import time

_LABELS={'play':'not-playing','تشغيل':'not-playing','pause':'playing','إيقاف مؤقت':'playing','ايقاف مؤقت':'playing'}


def button_state(buttons,pid):
    matches=[]
    for button in buttons:
        info=button.element_info
        if info.process_id!=pid or not button.is_visible() or not button.is_enabled():continue
        label=info.name.strip().casefold() if isinstance(info.name,str) else ''
        state=_LABELS.get(label)
        if state:matches.append((state,button))
    return matches[0] if len(matches)==1 else (None,None)


def change_playback(desired,pid,buttons,guard,*,clock=time.monotonic,sleep=time.sleep):
    if desired not in ('playing','not-playing') or not guard():return 'target-changed'
    state,button=button_state(buttons(),pid)
    if state is None:return 'state-unavailable'
    if state==desired:return 'already-observed' if guard() else 'target-changed'
    # Re-read the whole unique control immediately before invoking, not a
    # cached toggle decision; no general input or retry on uncertainty.
    fresh,button=button_state(buttons(),pid)
    if fresh==desired:return 'already-observed' if guard() else 'target-changed'
    if fresh!=state or button is None or not guard():return 'target-changed'
    label=button.element_info.name
    if (not isinstance(label,str) or _LABELS.get(label.strip().casefold())!=state
            or button.element_info.process_id!=pid or not button.is_visible()
            or not button.is_enabled() or not guard()):return 'target-changed'
    button.invoke()
    deadline=clock()+1.5
    for _ in range(12):
        if not guard():return 'effect-unverified'
        observed,_=button_state(buttons(),pid)
        if observed==desired:return 'observed' if guard() else 'effect-unverified'
        if clock()>=deadline:break
        sleep(.12)
    return 'effect-unverified'


def active_vlc(hwnd,pid,expected_path):
    if os.name!='nt':return False
    import ctypes as c
    from ctypes import wintypes as w
    from pathlib import Path
    u=c.WinDLL('user32');k=c.WinDLL('kernel32')
    u.GetForegroundWindow.restype=w.HWND
    u.GetWindowThreadProcessId.argtypes=[w.HWND,c.POINTER(w.DWORD)]
    u.GetAsyncKeyState.argtypes=[c.c_int];u.GetAsyncKeyState.restype=c.c_short
    if u.GetForegroundWindow()!=hwnd or any(u.GetAsyncKeyState(v)&0x8000 for v in (0x11,0x12,0x10,0x1b,1,2,4,5,6)):return False
    owner=w.DWORD();u.GetWindowThreadProcessId(hwnd,c.byref(owner))
    if owner.value!=pid:return False
    k.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];k.OpenProcess.restype=w.HANDLE
    k.QueryFullProcessImageNameW.argtypes=[w.HANDLE,w.DWORD,w.LPWSTR,c.POINTER(w.DWORD)]
    k.CloseHandle.argtypes=[w.HANDLE]
    handle=k.OpenProcess(0x1000,False,pid)
    if not handle:return False
    try:
        buf=c.create_unicode_buffer(32768);n=w.DWORD(len(buf))
        if not k.QueryFullProcessImageNameW(handle,0,buf,c.byref(n)):return False
        path=Path(buf.value)
        return path.name.casefold()=='vlc.exe' and path.resolve(strict=True)==Path(expected_path).resolve(strict=True) and u.GetForegroundWindow()==hwnd
    finally:k.CloseHandle(handle)


def main():
    if os.name!='nt' or len(sys.argv)!=5:return 2
    try:
        hwnd,pid=int(sys.argv[1]),int(sys.argv[2]);desired,path=sys.argv[3:5]
        if hwnd<=0 or pid<=0 or desired not in ('playing','not-playing'):return 2
        guard=lambda:active_vlc(hwnd,pid,path)
        if not guard():result='target-changed'
        else:
            from pywinauto import Desktop
            desktop=Desktop(backend='uia')
            def buttons():
                if not guard():return ()
                root=desktop.window(handle=hwnd).wrapper_object()
                if root.element_info.process_id!=pid:return ()
                found=root.descendants(control_type='Button')
                return found if len(found)<=128 else ()
            result=change_playback(desired,pid,buttons,guard)
        print(json.dumps(result));return 0
    except Exception:
        # Exception might occur after invocation: do not claim no effect or retry.
        print(json.dumps('effect-unverified'));return 0


if __name__=='__main__':raise SystemExit(main())
