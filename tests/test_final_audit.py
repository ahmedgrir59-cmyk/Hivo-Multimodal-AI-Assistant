import math
import struct
import unittest
import tempfile
import wave
from pathlib import Path
from unittest.mock import MagicMock
from multimodal_assistant.desktop_control import DesktopSession,DesktopAction,parse_desktop
from multimodal_assistant.gestures import GestureIntent,GestureIntentKind
from multimodal_assistant.audio_input import WavAudioSource,AudioReadKind
from multimodal_assistant.gesture_pipeline import GestureFramePipeline
from multimodal_assistant.signal_analysis import features,synthetic_experiment,read_wav
from test_release_audit import Backend

class FinalAudit(unittest.TestCase):
    def setUp(self):
        self.now=100.
        self.b=Backend()
        self.s=DesktopSession(self.b,lambda:self.now)
        self.s.enable(True)
    def point(self):
        self.s.gesture(GestureIntent(GestureIntentKind.MOVE_CURSOR,self.now,x=.5,y=.5),"scroll",True)
        self.assertEqual(self.s.pump().kind,"target_selected")
    def test_hybrid_confirm_cancel_on_camera_pause(self):
        self.point()
        self.assertEqual(self.s.text("اقفل دي","audio",True).kind,"clarification_required")
        self.assertEqual(self.s.text("نعم","audio",True).kind,"staged")
        self.s.cancel_gesture()
        self.assertIsNone(self.s.pump())
        self.assertEqual(len(self.b.calls),1)
    def test_calibration_clears_staged_action(self):
        self.point()
        self.s.text("اضغط","audio",True)
        self.assertTrue(self.s.set_calibration(.2,False))
        self.assertIsNone(self.s.pump())
        self.assertIsNone(self.s.selected)
        self.assertEqual(self.s.margin,.2)
        self.assertFalse(self.s.mirror)
    def test_invalid_calibration(self):
        for v in (float("nan"),.5,-1,True,None):
            self.assertFalse(self.s.set_calibration(v,True))
    def test_bool_pointer_rejected(self):
        result=self.s.gesture(GestureIntent(GestureIntentKind.MOVE_CURSOR,self.now,x=True,y=.5),"scroll")
        self.assertEqual(result.kind,"rejected")
    def test_normalized_command_aliases(self):
        self.assertEqual(parse_desktop("حرك الماوس لليمين"),DesktopAction("relative",(1,0)))
        self.assertEqual(parse_desktop("الشريحة التالية"),DesktopAction("page",1))
        self.assertIsNone(parse_desktop("ما تحركش الماوس لليمين"))
        self.s.text("افتح","audio")
        self.assertEqual(self.s.text("NOTEPAD","audio").kind,"staged")
    def test_wav_source_restarts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.wav"
            with wave.open(str(path),"wb") as f:
                f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
                f.writeframes(b"\\x01\\x00"*20)
            source=WavAudioSource(path)
            for _ in range(2):
                source.start()
                self.assertEqual(source.read(.1).kind,AudioReadKind.FRAME)
                self.assertEqual(source.read(.1).kind,AudioReadKind.END_OF_STREAM)
                self.assertTrue(source.close())
            self.assertEqual(read_wav(path)[1],16000)
    def test_cleanup_false_is_not_success(self):
        source=MagicMock()
        source.close.return_value=False
        self.assertFalse(GestureFramePipeline._close_resource(source))
    def test_mfcc_silence_finite(self):
        import numpy as np
        out=features(bytes(32000),16000)
        self.assertEqual(out["mfcc"].shape,(99,13))
        self.assertTrue(np.isfinite(out["mfcc"]).all())
        self.assertEqual(out["rms"],0.)
    def test_mfcc_short_and_boundaries(self):
        import numpy as np
        self.assertEqual(features(b"\\0\\0",8000)["mfcc"].shape,(1,13))
        for pcm,rate in ((b"1",16000),(b"",16000),(b"\\0\\0",0),(bytes(256002),16000)):
            with self.assertRaises(ValueError): features(pcm,rate)
    def test_synthetic_dsp_snr_improves(self):
        r=synthetic_experiment()
        self.assertGreater(r["snr_after_db"],r["snr_before_db"])
        self.assertEqual(len(r["mfcc_mean_before"]),13)

    def test_invalid_gesture_timestamp(self):
        for value in (None,True,float("inf"),"100"):
            result=self.s.gesture(GestureIntent(GestureIntentKind.LEFT_CLICK,value),"scroll")
            self.assertEqual(result.kind,"rejected")
        self.assertIsNone(self.s.pump())
    def test_mode_reset_and_stop_under_repeated_actions(self):
        for i in range(500):
            self.s.text("انزل","audio")
            if i%3==0:
                self.s.reset_transient()
                self.assertIsNone(self.s.pump())
            else:
                self.s.pump()
        self.s.stop()
        n=len(self.b.calls)
        for _ in range(100):
            self.s.text("اضغط","audio")
            self.assertIsNone(self.s.pump())
        self.assertEqual(len(self.b.calls),n)
    def test_native_rejects_invalid_payload_before_any_input(self):
        from multimodal_assistant.win_desktop import NativeDesktop
        native=NativeDesktop()
        native.available=True
        native.emergency_pressed=lambda:False
        native.u=MagicMock()
        for action in (DesktopAction("scroll",1000),DesktopAction("grid",0),
                       DesktopAction("move",(float("nan"),0)),DesktopAction("zoom",True)):
            self.assertEqual(native.execute(action,None).kind,"rejected")
        self.assertEqual(native.u.mock_calls,[])

    def test_noise_calibration(self):
        from multimodal_assistant.runtime_metrics import VoiceGate
        gate=VoiceGate()
        self.assertFalse(gate.calibrate([.01,.5,.01]))
        self.assertTrue(gate.calibrate([.01,.02,.015]))
        self.assertEqual(gate.noise,.015)
        self.assertFalse(gate.speech)
        self.assertFalse(gate.feed(struct.pack("<h",500)*1000,1000)[1])
        self.assertFalse(gate.speech)
        gate.feed(struct.pack("<h",4000)*1000,1000)
        self.assertTrue(gate.speech)

    def test_worker_calibrates_before_decoding(self):
        import queue
        from unittest.mock import patch
        from multimodal_assistant.desktop_app import _AudioWorker
        from multimodal_assistant.audio_input import AudioChunk,AudioReadResult,AudioReadKind
        from test_desktop_app_workers import RecordingDispatcher,FakeVosk
        class Source:
            closed=False
            def start(self): pass
            def read(self,_):
                import time
                try: pcm=next(self.frames)
                except StopIteration: return AudioReadResult(AudioReadKind.END_OF_STREAM)
                return AudioReadResult(AudioReadKind.FRAME,AudioChunk(pcm,16000,time.monotonic()))
            def close(self): self.closed=True; return True
        src=Source()
        quiet=struct.pack("<h",300)*3200
        speech=struct.pack("<h",5000)*3200
        src.frames=iter([quiet,quiet,quiet,speech,speech])
        dispatch=RecordingDispatcher(src)
        worker=_AudioWorker(lambda:src,dispatch,queue.Queue(),auto_end=True,calibrate=True)
        with patch("multimodal_assistant.desktop_app._load_local_vosk_model",return_value=(FakeVosk,object())):
            worker.start(); worker._thread.join(2)
        self.assertFalse(worker.running)
        self.assertTrue(dispatch.closed_when_dispatched)
        self.assertEqual(len(dispatch.calls),1)
