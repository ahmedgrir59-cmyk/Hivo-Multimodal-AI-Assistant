"""Optional local Sherpa-ONNX Whisper candidate, disabled by default.

Use only after the same-audio comparison and explicit owner approval. No model
or package download is performed. The offline stream sees one bounded utterance.
"""
from array import array
import importlib
import json
from pathlib import Path
import sys
import threading

ASSETS = ('tiny-encoder.int8.onnx', 'tiny-decoder.int8.onnx', 'tiny-tokens.txt')
_lock = threading.Lock()
_loaded = None


def load_factory(model_dir):
    """Lazily load one local model in this process and return a per-turn factory."""
    global _loaded
    if not model_dir:
        raise FileNotFoundError('approved Whisper model directory not configured')
    root = Path(model_dir).resolve(strict=True)
    for name in ASSETS:
        p = root / name
        if not p.is_file() or p.stat().st_size <= 0:
            raise FileNotFoundError('missing local Whisper asset: ' + name)
    with _lock:
        if _loaded is None:
            sherpa = importlib.import_module('sherpa_onnx')
            model = sherpa.OfflineRecognizer.from_whisper(
                encoder=str(root/ASSETS[0]), decoder=str(root/ASSETS[1]),
                tokens=str(root/ASSETS[2]), language='ar', task='transcribe',
                num_threads=2, provider='cpu')
            _loaded = (root, model)
        if _loaded[0] != root:
            raise RuntimeError('restart Hivo before changing the loaded ASR model')
        model = _loaded[1]
    return lambda rate: WhisperPCMRecognizer(model, rate)


class WhisperPCMRecognizer:
    """Adapter for the existing guarded utterance decoder's recognizer contract.

    Sherpa's OfflineStream accepts all PCM at once and performs resampling. No
    Vosk endpoint callbacks are fabricated. Audio is held only in a bounded buffer.
    """
    def __init__(self, model, sample_rate):
        if type(sample_rate) is not int or not 16000 <= sample_rate <= 48000:
            raise ValueError('unsupported sample rate')
        self.model = model
        self.rate = sample_rate
        self._data = bytearray()
        self._closed = False

    def AcceptWaveform(self, pcm):
        if self._closed or not isinstance(pcm, bytes) or not pcm or len(pcm)%2:
            raise ValueError('invalid Whisper PCM or closed recognizer')
        if len(self._data)+len(pcm) > self.rate*16:
            self._closed = True
            self._data.clear()
            raise ValueError('Whisper utterance exceeds eight seconds')
        self._data.extend(pcm)
        return False

    def Result(self):
        raise RuntimeError('offline Whisper has no streaming endpoint result')

    def FinalResult(self):
        if self._closed:
            raise RuntimeError('Whisper utterance already consumed')
        self._closed = True
        try:
            # Avoid empty/very short input reaching native feature extraction.
            if len(self._data) < self.rate//5:
                return json.dumps({'text':''})
            pcm = array('h')
            pcm.frombytes(self._data)
            if sys.byteorder != 'little':
                pcm.byteswap()
            stream = self.model.create_stream()
            stream.accept_waveform(self.rate, [x/32768.0 for x in pcm])
            self.model.decode_stream(stream)
            text = stream.result.text
            if not isinstance(text,str) or len(text)>256:
                return json.dumps({'text':''})
            # Do not strip question marks, negation, or sentence punctuation.
            # A questionable transcript must remain non-actionable.
            return json.dumps({'text':text}, ensure_ascii=False)
        finally:
            self._data.clear()
