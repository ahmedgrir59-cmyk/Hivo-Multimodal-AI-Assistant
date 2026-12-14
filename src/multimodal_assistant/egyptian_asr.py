"""Offline Egyptian ASR client. Audio remains in RAM, isolated from Tk/native Vosk."""
import base64
import json
import os
from pathlib import Path
from .resident_worker import ResidentWorker
from .runtime_metrics import voice_cpu_threads, memory

ASSETS = ('config.json','model.bin','tokenizer.json','preprocessor_config.json','vocabulary.json')
POOL = ResidentWorker(idle_seconds=120, max_request=1100000)


def load_factory(model_dir, interpreter, stop):
    root = Path(model_dir or '').resolve(strict=True)
    python = Path(interpreter or '').resolve(strict=True)
    if not model_dir or not interpreter or not python.is_file() or not all((root/n).is_file() and (root/n).stat().st_size > 0 for n in ASSETS):
        raise FileNotFoundError('Egyptian Whisper assets missing')
    return lambda rate: EgyptianRecognizer(root, python, rate, stop)


class EgyptianRecognizer:
    def __init__(self, root, python, rate, stop, pool=POOL):
        if type(rate) is not int or not 16000 <= rate <= 48000:
            raise ValueError('invalid audio rate')
        self.root, self.python, self.rate, self.stop, self.pool = root, python, rate, stop, pool
        self.data = bytearray()
        self.closed = False

    def AcceptWaveform(self, pcm):
        if self.closed or not isinstance(pcm, bytes) or not pcm or len(pcm)%2 or len(self.data)+len(pcm)>self.rate*16:
            self.closed=True; self.data.clear(); raise ValueError('invalid or oversized utterance')
        self.data.extend(pcm)
        return False

    def Result(self):
        raise RuntimeError('offline recognizer has no intermediate result')

    def FinalResult(self):
        if self.closed: raise RuntimeError('utterance consumed')
        self.closed=True
        try:
            if self.stop.is_set() or len(self.data)<self.rate//5: return '{"text":""}'
            free=memory()[1]
            if type(free) is int and free<1536*1024**2: raise RuntimeError('ASR resource budget')
            env=os.environ.copy(); env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            req=self.pool.submit([str(self.python),'-I',str(Path(__file__).with_name('egyptian_asr_worker.py')),str(self.root),str(voice_cpu_threads())],env,{'rate':self.rate,'pcm':base64.b64encode(self.data).decode('ascii')},45)
            while not req.finished.wait(.05):
                if self.stop.is_set():
                    req.kill(); req.finished.wait(3); return '{"text":""}'
            if self.stop.is_set():return '{"text":""}'
            if req.returncode!=0:raise RuntimeError('Egyptian ASR worker failed: '+str(req.error))
            value=req.value
            if not isinstance(value,str) or len(value)>256:raise ValueError('invalid ASR output')
            return json.dumps({'text':value},ensure_ascii=False)
        finally:self.data.clear()
