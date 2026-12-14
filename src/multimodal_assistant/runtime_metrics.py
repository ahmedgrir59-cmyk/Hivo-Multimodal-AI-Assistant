"""Local resource sample and bounded, dependency-free PCM analysis."""
import os, time, math, array, sys
from dataclasses import dataclass

PROFILES = {"Eco": (640,480,12), "Balanced": (640,480,20), "Performance": (1280,720,25)}

def memory():
    """(total system bytes, available bytes, process RSS); None if unavailable."""
    try:
        if os.name == "nt":
            import ctypes as c
            from ctypes import wintypes as w
            class Mem(c.Structure):
                _fields_=[("length",w.DWORD),("load",w.DWORD)]+[(n,c.c_ulonglong) for n in ("total","avail","page_total","page_avail","virtual_total","virtual_avail","extended")]
            class Counters(c.Structure):
                _fields_=[("cb",w.DWORD),("faults",w.DWORD)]+[(n,c.c_size_t) for n in ("peak","rss","quota_peak","quota","np_peak","np","page","page_peak")]
            m=Mem(); m.length=c.sizeof(m)
            k=c.WinDLL("kernel32"); k.GetCurrentProcess.restype=w.HANDLE
            if not k.GlobalMemoryStatusEx(c.byref(m)): return None,None,None
            p=Counters(); p.cb=c.sizeof(p)
            ps=c.WinDLL("psapi"); ps.GetProcessMemoryInfo.argtypes=[w.HANDLE,c.POINTER(Counters),w.DWORD]
            ok=ps.GetProcessMemoryInfo(k.GetCurrentProcess(),c.byref(p),p.cb)
            return m.total,m.avail,p.rss if ok else None
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as f:
                info={line.split(":")[0]: int(line.split()[1])*1024 for line in f if len(line.split())>=2}
            with open("/proc/self/statm") as f:
                rss=int(f.read().split()[1])*os.sysconf("SC_PAGE_SIZE")
            return info.get("MemTotal"),info.get("MemAvailable"),rss
    except (OSError,ValueError,AttributeError):
        pass
    return None,None,None

def system_cpu_times():
    """Return cumulative (idle, total) system CPU times, or None."""
    try:
        if os.name == "nt":
            import ctypes as c
            from ctypes import wintypes as w
            idle, kernel, user = w.FILETIME(), w.FILETIME(), w.FILETIME()
            k = c.WinDLL("kernel32")
            if not k.GetSystemTimes(c.byref(idle), c.byref(kernel), c.byref(user)):
                return None
            def ticks(v): return (v.dwHighDateTime << 32) | v.dwLowDateTime
            return ticks(idle), ticks(kernel)+ticks(user)
        with open("/proc/stat") as f:
            vals=[int(v) for v in f.readline().split()[1:9]]
        return vals[3]+vals[4],sum(vals)
    except (OSError, ValueError, AttributeError, IndexError):
        return None

class ResourceMonitor:
    def __init__(self):
        self.last=(time.monotonic(),time.process_time())
        self.cpu=None
        self.system_cpu=None
        self.available_bytes=None
        self.last_system=system_cpu_times()
        self.current="Eco"
        self.changed=-1000.0
    def sample(self):
        now, cpu=time.monotonic(),time.process_time()
        elapsed=now-self.last[0]
        self.cpu=max(0,(cpu-self.last[1])*100/elapsed/max(1,os.cpu_count() or 1)) if elapsed>0 else None
        self.last=now,cpu
        times=system_cpu_times()
        if times is not None and self.last_system is not None:
            di=times[0]-self.last_system[0]; dt=times[1]-self.last_system[1]
            self.system_cpu=max(0,min(100,100*(1-di/dt))) if dt>0 else None
        else:
            self.system_cpu=None
        self.last_system=times
        total,free,rss=memory()
        self.available_bytes=free
        return self.cpu,total,free,rss
    def auto(self,total,free,cpu=None):
        now=time.monotonic()
        candidate="Eco"
        if total is not None and free is not None:
            if total>=16*1024**3 and free>=6*1024**3: candidate="Performance"
            elif total>=8*1024**3 and free>=3*1024**3: candidate="Balanced"
        if cpu is not None and cpu>70: candidate="Eco"
        rank={"Eco":0,"Balanced":1,"Performance":2}
        # Reduce load promptly; require a cooldown before increasing quality.
        if rank[candidate]<rank[self.current] or now-self.changed>=30:
            if self.current!=candidate: self.current=candidate; self.changed=now
        return self.current

def effective_camera_profile(monitor, choice, total, free, cpu):
    """Manual choice is a ceiling; severe known pressure demotes immediately.

    Use the existing automatic profile hysteresis for restoration as well.
    Unknown available RAM selects Eco; unknown CPU is not a measured safe load.
    """
    automatic=monitor.auto(total,free,cpu)
    if choice not in PROFILES:
        return automatic
    rank={name:i for i,name in enumerate(PROFILES)}
    return choice if rank[choice] <= rank[automatic] else automatic


def conversation_pressure(available):
    return type(available) is int and available < 1536*1024**2


# One conservative CPU policy for optional voice inference. These are heuristics,
# not model requirements or measured hardware guarantees. Cached WAV is cheaper.
def voice_cpu_threads(logical_cpus=None):
    if logical_cpus is None: logical_cpus=os.cpu_count() or 1
    return max(1,min(4,int(logical_cpus)//2))


def neural_voice_admitted(available_bytes):
    # Do not start a cold optional model under known severe memory pressure.
    # Unknown metrics are not grounds for changing an explicitly approved backend.
    return available_bytes is None or available_bytes >= 1536*1024**2

def pcm_rms(pcm):
    if not pcm or len(pcm)%2: return 0.0
    a=array.array("h",pcm)
    if sys.byteorder!="little": a.byteswap()
    return math.sqrt(sum(v*v for v in a)/len(a))/32768

class VoiceGate:
    """Conservative auto-end after speech and sustained silence; 7s hard cap."""
    def __init__(self):
        self.elapsed=0; self.quiet=0; self.speech=False; self.noise=.003; self.onset=0.0
    def calibrate(self, levels):
        """Estimate an ambient floor from explicitly requested quiet samples."""
        if not levels or any(not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=.08 for v in levels):
            return False
        ordered=sorted(levels)
        self.noise=max(.001,ordered[len(ordered)//2])
        return True
    def feed(self,pcm,rate):
        duration=len(pcm)/(2*rate)
        rms=pcm_rms(pcm)
        self.elapsed+=duration
        # Decide using the previous noise estimate. Updating it with the
        # current speech onset can move the threshold above the onset itself.
        if rms>max(.012,self.noise*3):
            self.onset+=duration
            if self.speech or self.onset>=.10:
                self.speech=True; self.quiet=0
        else:
            self.onset=0.0
            if self.speech: self.quiet+=duration
            elif rms<.02: self.noise=.95*self.noise+.05*rms
        return rms, self.elapsed>=7 or (self.speech and self.quiet>=.8)
