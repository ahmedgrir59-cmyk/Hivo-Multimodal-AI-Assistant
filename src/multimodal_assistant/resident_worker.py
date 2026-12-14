"""One bounded, serial child per backend. Idle eviction and cancellation are explicit."""
import json
import subprocess
import threading
import time


class ResidentRequest:
    def __init__(self, pool, process):
        self.pool, self.process = pool, process
        self.finished = threading.Event()
        self.value = None
        self.error = None
        self.returncode = None
        self.cancelled = False
        self.partial = None

    def poll(self):
        return self.returncode if self.finished.is_set() else None

    def kill(self):
        self.pool.abort(self.process, request=self)

    terminate = kill


class ResidentWorker:
    def __init__(self, idle_seconds=90, max_request=16384):
        self.idle_seconds = idle_seconds
        self.max_request = max_request
        self._lock = threading.RLock()
        self._process = None
        self._key = None
        self._request = None
        self._last = 0

    def submit(self, args, env, value, timeout, *, stream=False):
        raw = json.dumps(value, ensure_ascii=True).encode('ascii') + b'\n'
        if len(raw) > self.max_request:
            raise ValueError('resident request too large')
        with self._lock:
            if self._request is not None:
                raise RuntimeError('resident worker busy')
            key = (tuple(args), tuple(sorted(env.items())))
            if self._process is not None and (self._key != key or self._process.poll() is not None):
                self._dispose()
            if self._process is None:
                self._process = subprocess.Popen(args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=None if env.get('HIVO_CANDIDATE_PROBE')=='1' else subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                self._key = key
            request = ResidentRequest(self, self._process)
            self._request = request
            threading.Thread(target=self._exchange, args=(request, raw, timeout, stream), daemon=True).start()
            return request

    def _dispose(self):
        p, self._process = self._process, None
        self._key = None
        if p is None:
            return
        try:
            if p.poll() is None:
                p.kill()
            p.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            # Keep ownership if the OS has not confirmed process exit.
            self._process = p
            raise RuntimeError('resident worker did not exit')
        finally:
            if p.poll() is not None:
                for stream in (p.stdin, p.stdout):
                    if stream is not None:
                        try: stream.close()
                        except OSError: pass

    def abort(self, process=None, request=None):
        with self._lock:
            if self._process is None or (process is not None and self._process is not process) or (request is not None and self._request is not request):
                return
            if self._request is not None:
                self._request.cancelled = True
                # Exchange thread owns pipe cleanup; killing unblocks readline.
                try:
                    if self._process.poll() is None: self._process.kill()
                except OSError:
                    pass
            else:
                self._dispose()

    def idle_launch(self):
        """A copy of the launch identity for a live, idle worker only."""
        with self._lock:
            if self._request is not None or self._process is None or self._process.poll() is not None or self._key is None:return None
            return self._key[0],dict(self._key[1])

    def expire(self, pressure=False):
        with self._lock:
            if self._request is None and self._process is not None and (pressure or time.monotonic()-self._last>=self.idle_seconds):
                self._dispose()

    def _exchange(self, request, raw, timeout, stream):
        p = request.process
        timed_out = threading.Event()
        def deadline():
            timed_out.set()
            self.abort(p, request=request)
        timer = threading.Timer(timeout, deadline)
        timer.daemon = True
        timer.start()
        try:
            p.stdin.write(raw); p.stdin.flush()
            line = p.stdout.readline(4097)
            if not line.endswith(b'\n') or len(line)>4096:
                raise ValueError('invalid worker frame')
            value = json.loads(line)
            if stream and isinstance(value, dict) and set(value)=={'partial'}:
                part=value['partial']
                if not isinstance(part,str) or not 1<=len(part)<=320:
                    raise ValueError('invalid partial')
                with self._lock:
                    if not request.cancelled and not timed_out.is_set(): request.partial=part
                line=p.stdout.readline(4097)
                if not line.endswith(b'\n') or len(line)>4096:raise ValueError('invalid final frame')
                value=json.loads(line)
                if not isinstance(value,str):raise ValueError('invalid streamed final')
            request.value = value
            if timed_out.is_set(): raise TimeoutError()
            request.returncode = 0
        except (OSError, ValueError, TimeoutError):
            request.error = 'local-model-timeout' if timed_out.is_set() else 'local-model-failed'
            request.partial = None
            request.returncode = 1
        finally:
            timer.cancel()
            with self._lock:
                if request.cancelled:
                    request.returncode = 1
                    request.value = None
                    request.partial = None
                    request.error = "local-model-timeout" if timed_out.is_set() else "local-model-cancelled"
                if request.returncode != 0 or p.poll() is not None:
                    try: self._dispose()
                    except RuntimeError: request.error = 'worker-cleanup-failed'
                self._request = None
                self._last = time.monotonic()
                request.finished.set()
