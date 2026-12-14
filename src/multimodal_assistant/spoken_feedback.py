"""Optional local Windows Arabic speech; no service, no recorded audio."""
from __future__ import annotations

import os
import subprocess
import time
import sys
import wave
import hashlib
from pathlib import Path

CACHE_VERSION = "kemetone-strict-v1"

# Fixed feedback strings only, never user text or a shell command.
PROMPTS = {
    "scroll_direction": "تقصد سكرول لفوق ولا لتحت؟",
    "wake": "نعم",
    "profile_saved": "تمام، حفظت تفضيلاتك.",
    "hello": "أهلا، معاك. تحب أساعدك في إيه؟",
    "thanks": "العفو، تحت أمرك.",
    "identity": "أنا مساعدك المحلي للتحكم في الكمبيوتر.",
    "sleep": "تمام، ناديني لو احتجتني.",
    "clarify": "تقصد الاختيار الأول ولا الاختيار الثاني؟",
    "unknown": "مفهمتش الأمر. ممكن تقوله تاني؟",
    "done": "تمام، عملت اللي طلبته.",
    "failed": "معلش، مقدرتش أنفذ الطلب.",
    "desktop_permission": "أقدر أفتح البرنامج، بس فعّل التحكم في ويندوز من الإعدادات الأول.",
    "chat_failed": "معلش، الرد ما اكتملش. جرب تاني.",
    "sent": "أرسلت الأمر للبرنامج.",
    "choose_app": "تقصد أنهي برنامج؟ قول اسم البرنامج.",
    "confirm_close": "أقفل النافذة؟ قول أيوه أو لأ.",
    "cancelled": "تم إلغاء الاختيار.",
    "memory_confirm": "لو ده المعنى اللي تقصده، قول احفظ التعبير، أو إلغاء.",
    "memory_saved": "تمام، حفظت التعبير. تقدر تستخدمه بعد كده.",
    "fact_confirm": "لو عايزني أفتكر المعلومة دي، قول احفظ المعلومة.",
    "fact_saved": "تمام، حفظت المعلومة عندي.",
    "fact_missing": "ملقيتش معلومة محفوظة بالاسم ده.",
    "media_toggle": "مش قادر أعرف حالة الفيديو. لو عايز تبدل التشغيل قول تشغيل أو إيقاف الفيديو.",
    "gesture_confirm": "افتح كف إيدك وبعدين ضم الصباعين للتأكيد.",
}

_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$s = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
  $v = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'ar' } | Select-Object -First 1
  if (-not $v) { exit 3 }
  $s.SelectVoice($v.VoiceInfo.Name)
  $s.Speak([Console]::In.ReadToEnd())
} finally { $s.Dispose() }
"""


class LocalSpeech:
    def __init__(self, cache_dir=None, *, resident=False):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.backend_name = "Windows voice"
        self._process = None
        self._started = None
        self._cached_key = None
        self._personal_fallback = None
        self._resource_limited = False
        self._process_timeout = 12.0
        self._resident = None
        if resident:
            from .resident_worker import ResidentWorker
            self._resident = ResidentWorker(idle_seconds=90)


    @property
    def neural_configured(self):
        # The owner must configure both paths after model/rights acceptance.
        return bool(os.environ.get("HIVO_KEMETONE_PYTHON") and os.environ.get("HIVO_KEMETONE_MODEL_DIR"))

    @property
    def busy(self):
        return self._process is not None and self._process.poll() is None

    @property
    def awaiting_poll(self):
        """Keep capture blocked until exit has been consumed, not just observed."""
        return self._process is not None

    def poll(self):
        if self._process is None:
            return None
        if self.busy:
            if self._started is not None and time.monotonic()-self._started > self._process_timeout:
                self._cached_key = None  # Timeout/cancellation must not restart speech.
                self._personal_fallback = None
                try: self._process.kill()
                except OSError: pass
            return None
        code = self._process.poll()
        from .resident_worker import ResidentRequest
        if isinstance(self._process, ResidentRequest) and self._process.value is not True:
            code = 1
        self._process = None
        self._started = None
        key, self._cached_key = self._cached_key, None
        personal, self._personal_fallback = self._personal_fallback, None
        if code != 0 and personal is not None:
            if self._speak_windows_text(personal): return None
        if code != 0 and key is not None:
            # Cache playback can fail AFTER spawning. Retry local fallback once,
            # keeping the microphone blocked until that process exits as well.
            if self._speak_windows(key):
                return None
        return code

    def speak(self, key):
        if os.name != "nt" or key not in PROMPTS or self._process is not None:
            return False
        self._resource_limited = False
        # Pre-rendered fixed prompts avoid holding the neural model in RAM.
        # No model loading, network, or arbitrary input occurs during playback.
        cached = self.cached_prompt(key)
        if cached is not None:
            try:
                self._process = subprocess.Popen(
                    [sys.executable, "-I", "-c", "import sys,winsound; winsound.PlaySound(sys.argv[1], winsound.SND_FILENAME | winsound.SND_NODEFAULT)", str(cached)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self._started = time.monotonic()
                self._process_timeout = 12.0
                self.backend_name = "Kemetone (cached)"
                self._cached_key = key
                return True
            except OSError:
                self.stop()
                if self._process is not None:
                    return False
                # Process could not even start: safe to try the existing local fallback.
        if self.neural_configured and self._start_neural(key=key, fallback_key=key):
            return True
        return self._speak_windows(key)

    def speak_text(self, text, *, fallback_key=None):
        """Generate ephemeral Arabic speech in the explicitly configured local env."""
        if (os.name != "nt" or self._process is not None or not self.neural_configured
                or not self._valid_text(text) or (fallback_key is not None and fallback_key not in PROMPTS)):
            return False
        return self._start_neural(text=text, fallback_key=fallback_key)

    def speak_personalized(self, text, *, conversational=False):
        """Private validated text, never cached or sent to shell/network."""
        if os.name != "nt" or self._process is not None or not self._valid_text(text):
            return False
        self._resource_limited = False
        incremental = conversational and self._resident is not None
        if self.neural_configured:
            started = self._start_neural(text=text, conversational=True) if incremental else self._start_neural(text=text)
            if started:
                # A partial conversation may already have played. Do not replay
                # the entire response on the fallback after a late failure.
                self._personal_fallback = None if conversational else text
                return True
            # A configured Egyptian voice must not silently turn into MSA.
            if conversational:
                return False
        if conversational:
            # No silent change of dialect when the approved voice is missing.
            return False
        return self._speak_windows_text(text)

    def _valid_text(self, text):
        from .neural_voice import valid_arabic_text, speech_segments
        if self._resident is None: return valid_arabic_text(text)
        try: speech_segments(text); return True
        except ValueError: return False

    def expire(self, pressure=False):
        if self._resident is not None: self._resident.expire(pressure)

    def _start_neural(self, *, key=None, text=None, fallback_key=None, conversational=False):
        if self._process is not None:
            return False
        from .runtime_metrics import memory, neural_voice_admitted
        if not neural_voice_admitted(memory()[1]):
            self._resource_limited = True
            return False
        try:
            interpreter = Path(os.environ["HIVO_KEMETONE_PYTHON"]).resolve(strict=True)
            model = Path(os.environ["HIVO_KEMETONE_MODEL_DIR"]).resolve(strict=True)
            script = Path(__file__).resolve().parents[2]/"scripts"/"build_kemetone_cache.py"
            if not interpreter.is_file() or not model.is_dir() or not script.is_file():
                return False
            args = [str(interpreter), "-I", "-B", str(script), "--model-dir", str(model), "--play"]
            if self._resident is not None:
                env=os.environ.copy(); env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
                self._process=self._resident.submit(args+['--resident'],env,{'key':key} if key is not None else {'conversation' if conversational else 'text':text},90)
                self._started=time.monotonic(); self._process_timeout=95.0
                self.backend_name='Kemetone (resident)'; self._cached_key=fallback_key
                return True
            args += ["--key", key] if key is not None else ["--text-stdin"]
            self._process = subprocess.Popen(args, stdin=subprocess.DEVNULL if text is None else subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._started = time.monotonic()
            self._process_timeout = 30.0
            self.backend_name = "Kemetone (generating)"
            self._cached_key = fallback_key
            if text is not None:
                self._process.stdin.write(text.encode("utf-8"))
                self._process.stdin.close()
            return True
        except (OSError, ValueError, KeyError, RuntimeError):
            self.stop()
            return False

    def _speak_windows(self, key):
        return self._speak_windows_text(PROMPTS[key])

    def _speak_windows_text(self, text):
        if self._process is not None:
            return False
        self._process_timeout = 12.0
        self.backend_name = "Windows voice (low RAM fallback)" if self._resource_limited else "Windows voice (fallback)"
        # -EncodedCommand passes a fixed script as data, not user-controlled code.
        import base64
        encoded = base64.b64encode(_SCRIPT.encode("utf-16-le")).decode("ascii")
        try:
            self._process = subprocess.Popen(
                [os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe"), "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._started = time.monotonic()
            self._process.stdin.write(text.encode("utf-8"))
            self._process.stdin.close()
            return True
        except (OSError, ValueError):
            self.stop()
            return False

    def cached_prompt(self, key):
        if self.cache_dir is None or key not in PROMPTS:
            return None
        filename = key + "-" + hashlib.sha256(PROMPTS[key].encode("utf-8")).hexdigest()[:16] + ".wav"
        path = self.cache_dir / filename
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
                return None
            with wave.open(str(path), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1,2,24000):
                    return None
                n = wav.getnframes()
                if not 0 < n <= 240000:
                    return None
                pcm = wav.readframes(n)
                if len(pcm) != n*2:
                    return None
                # Reject a silent / effectively silent cache instead of reporting playback success.
                import struct
                if sum(abs(sample) >= 32 for (sample,) in struct.iter_unpack('<h', pcm)) < max(2, n // 100):
                    return None
            return path.resolve()
        except (OSError, EOFError, wave.Error):
            return None

    def stop(self):
        self._cached_key = None
        self._personal_fallback = None
        if self._resident is not None:
            try: self._resident.abort()
            except RuntimeError: self.backend_name = "Local model cleanup failed"
        if self._process is not None:
            if self.busy:
                try:
                    self._process.terminate()
                except OSError:
                    pass
            # Retain the process until exit, so microphone cannot reopen early.
            self.poll()
