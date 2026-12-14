"""Optional, nonblocking NVIDIA telemetry and conservative per-job offload.

No PATH lookup, no shell, no driver install. A failed/multiple/old sample is
unknown, never authorization for GPU use. GPU acceleration is explicit opt-in.
"""
from dataclasses import dataclass
from pathlib import Path
import os
import re
import stat
import subprocess
import threading
import time

MIB=1024**2

@dataclass(frozen=True)
class GPUReading:
    uuid: str
    total_mib: int
    free_mib: int
    utilization: int


def parse_reading(text):
    if not isinstance(text,str) or len(text)>1024:return None
    lines=text.strip().splitlines()
    if len(lines)!=1:return None
    parts=[x.strip() for x in lines[0].split(',')]
    if len(parts)!=4 or re.fullmatch(r'GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}',parts[0]) is None:return None
    if any(re.fullmatch(r'[0-9]{1,8}',x) is None for x in parts[1:]):return None
    total,free,util=map(int,parts[1:])
    if not 0<=free<=total<=1024*1024 or total==0 or not 0<=util<=100:return None
    return GPUReading(parts[0],total,free,util)


def gpu_layers(size, reading, *, enabled=False, blocks=None):
    # All layers only if a sole device has generous slack. Partial offload
    # cannot be budgeted safely from GGUF file size without model metadata.
    if not enabled or not isinstance(reading,GPUReading) or type(size) is not int or size<=4:return 0
    if reading.utilization>50:return 0
    required=(size*3+2*MIB-1)//(2*MIB)+1024
    if reading.free_mib>=required:return -1
    # Conservative partial placement: reserve 1 GiB plus 50% overhead,
    # use at most half of the blocks to limit uncertain tensor distribution.
    if type(blocks) is not int or not 8<=blocks<=128:return 0
    spare=max(0,reading.free_mib-1024)*MIB
    per=(size*3+2*blocks-1)//(2*blocks)
    return min(blocks//2,spare//per) if spare>=512*MIB else 0


def gpu_pressure(reading):
    return isinstance(reading,GPUReading) and reading.free_mib<384


def _trusted_executable():
    if os.name!='nt':return None
    candidates=[]
    # Ask the OS for its actual system and Program Files directories. Do not
    # trust PATH or a caller-supplied SystemRoot/ProgramFiles override.
    try:
        import ctypes as c
        from ctypes import wintypes as w
        buf=c.create_unicode_buffer(32768)
        fn=c.WinDLL('kernel32').GetSystemDirectoryW;fn.argtypes=[w.LPWSTR,w.UINT];fn.restype=w.UINT
        n=fn(buf,len(buf))
        if 0<n<len(buf):candidates.append(Path(buf.value)/'nvidia-smi.exe')
        folder=c.create_unicode_buffer(260)
        fn=c.WinDLL('shell32').SHGetFolderPathW;fn.argtypes=[w.HWND,c.c_int,w.HANDLE,w.DWORD,w.LPWSTR];fn.restype=c.c_long
        if fn(None,0x26,None,0,folder)==0:candidates.append(Path(folder.value)/'NVIDIA Corporation'/'NVSMI'/'nvidia-smi.exe')
    except (OSError,AttributeError):return None
    for path in candidates:
        try:
            if not path.is_absolute() or str(path).startswith(('\\\\','//')) or '..' in path.parts:continue
            for item in (path,*path.parents):
                info=item.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&0x400:raise ValueError('reparse')
            if path.is_file():return path
        except (OSError,ValueError):continue
    return None


def sample_gpu():
    path=_trusted_executable()
    if path is None:return None
    try:
        result=subprocess.run([str(path),'--query-gpu=uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],
                              stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=2,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),check=False)
        return parse_reading(result.stdout.decode('ascii')) if result.returncode==0 else None
    except (OSError,subprocess.TimeoutExpired,UnicodeError):return None


class GPUProbe:
    def __init__(self, *, clock=time.monotonic, sampler=sample_gpu):
        self.clock=clock;self.sampler=sampler;self.lock=threading.Lock()
        self._thread=None;self._attempt=-1000.;self._sample=None;self._at=-1000.;self._closed=False
    @property
    def running(self):
        with self.lock:return self._thread is not None and self._thread.is_alive()
    def close(self):
        with self.lock:self._closed=True;self._sample=None
    def poll(self):
        with self.lock:
            now=self.clock()
            if self._closed or (self._thread is not None and self._thread.is_alive()) or now-self._attempt<5:return
            if self.sampler is sample_gpu and os.name!='nt':return
            self._attempt=now
            self._thread=threading.Thread(target=self._read,name='hivo-gpu-telemetry',daemon=True)
            self._thread.start()
    def _read(self):
        try:value=self.sampler()
        except Exception:value=None
        with self.lock:
            if not self._closed:self._sample=value;self._at=self.clock()
    def current(self):
        with self.lock:return self._sample if self.clock()-self._at<=8 else None
