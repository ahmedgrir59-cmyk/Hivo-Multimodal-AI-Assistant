"""One bounded VLC UIA subprocess; started only by the desktop owner pump."""
import json
from pathlib import Path
import subprocess
import sys
import threading

_RESULTS={'observed','already-observed','target-changed','state-unavailable','effect-unverified'}

class MediaJob:
    def __init__(self,target,desired,path,timeout=5):
        self.target=target;self.desired=desired;self.result=None
        self.finished=threading.Event();self.cancelled=threading.Event();self.process=None
        try:
            self.process=subprocess.Popen([sys.executable,'-I',str(Path(__file__).with_name('media_worker.py').resolve()),str(target.hwnd),str(target.pid),desired,str(path)],
                stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.thread=threading.Thread(target=self._wait,args=(timeout,),daemon=True,name='hivo-vlc-uia');self.thread.start()
        except (OSError,RuntimeError,ValueError):
            if self.process is not None:
                try:self.process.kill();self.process.communicate(timeout=1)
                except (OSError,subprocess.TimeoutExpired):pass
            self.result='effect-unverified';self.finished.set()
    def cancel(self):
        self.cancelled.set()
        if self.process is not None and self.process.poll() is None:
            try:self.process.kill()
            except OSError:pass
    def _wait(self,timeout):
        try:
            try:out,_=self.process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill();self.process.communicate();self.result='effect-unverified';return
            if not self.cancelled.is_set() and self.process.returncode==0 and len(out)<=256:
                value=json.loads(out.decode('utf-8'))
                if isinstance(value,str) and value in _RESULTS:self.result=value
        except (OSError,ValueError,UnicodeError):pass
        finally:self.finished.set()
