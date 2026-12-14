"""Opt-in headphone interruption. This listener can only request stop of a reply.
No routing, saving, recording, or arbitrary commands. Not acoustic echo cancellation.
"""
import json
import math
import threading
import time
from .audio_input import AudioReadKind
from .text_command_parser import EgyptianTextCommandParser

STOP_PHRASES=frozenset(('وقف الرد','اسكت لحظه','اسكت لحظة','اسكت شويه','اسكت شوية','استني لحظه','استني لحظة','استنى لحظه','استنى لحظة'))

def is_stop(raw):
    try:
        if not isinstance(raw,str) or len(raw)>8192:return False
        data=json.loads(raw);text=data['text'];words=data['result']
        if not isinstance(text,str) or EgyptianTextCommandParser._normalize(text) not in STOP_PHRASES:return False
        if not isinstance(words,list) or not 2<=len(words)<=3:return False
        if EgyptianTextCommandParser._normalize(' '.join(w['word'] for w in words))!=EgyptianTextCommandParser._normalize(text):return False
        return all(type(w['conf']) in (int,float) and math.isfinite(w['conf']) and .85<=w['conf']<=1 for w in words)
    except (ValueError,TypeError,KeyError,AttributeError):return False

class BargeIn:
    def __init__(self,source_factory,recognizer_factory,*,limit=90):
        self.source_factory=source_factory;self.recognizer_factory=recognizer_factory;self.limit=limit
        self.stop_event=threading.Event();self.detected=threading.Event();self.error=None;self.cleanup_failed=False
        self.thread=threading.Thread(target=self.run,name='reply-interrupt-only',daemon=True)
    @property
    def running(self):return self.thread.is_alive()
    def start(self):self.thread.start()
    def request_stop(self):self.stop_event.set();return 'pending' if self.running else True
    def run(self):
        source=None
        try:
            source=self.source_factory()
            if self.stop_event.is_set():return
            source.start();rec=None;rate=None;end=time.monotonic()+self.limit
            while not self.stop_event.is_set() and time.monotonic()<end:
                frame=source.read(.10)
                if frame.kind==AudioReadKind.TIMEOUT:continue
                if frame.kind!=AudioReadKind.FRAME:raise RuntimeError('interrupt audio failure')
                chunk=frame.chunk
                if rec is None:rate=chunk.sample_rate_hz;rec=self.recognizer_factory(rate);rec.SetWords(True)
                if chunk.sample_rate_hz!=rate:raise ValueError('interrupt sample rate changed')
                if rec.AcceptWaveform(chunk.pcm16) and is_stop(rec.Result()) and not self.stop_event.is_set():
                    self.detected.set();break
        except Exception as exc:self.error=type(exc).__name__
        finally:
            if source is not None:
                try:self.cleanup_failed=source.close() is not True
                except Exception:self.cleanup_failed=True
