import queue, time, unittest, json
from unittest.mock import patch
from multimodal_assistant.voice_session import VoiceSession, is_wake, is_sleep, split_wake_command
from multimodal_assistant.desktop_app import _AudioWorker
from multimodal_assistant.audio_input import AudioChunk, AudioReadKind, AudioReadResult

class Source:
    def __init__(self, speech=True, close_ok=True):
        self.closed=False
        self.close_ok=close_ok
        # 2 quiet, 2 voiced, 5 quiet blocks. VAD closes after sustained silence.
        self.frames=[0]*2+([5000]*2 if speech else [])+[0]*6
    def start(self): pass
    def read(self, timeout):
        if not self.frames: return AudioReadResult(AudioReadKind.END_OF_STREAM)
        sample=self.frames.pop(0).to_bytes(2,"little",signed=True)
        return AudioReadResult(AudioReadKind.FRAME, AudioChunk(sample*3200,16000,time.monotonic()))
    def close(self):
        self.closed=True
        return self.close_ok

class Dispatcher:
    def __init__(self, source):
        self.source=source
        self.calls=[]
        from multimodal_assistant.text_command_parser import EgyptianTextCommandParser
        self.parser=EgyptianTextCommandParser()
    def dispatch(self, text, timestamp):
        assert self.source.closed
        if self.parser.parse(text,timestamp=timestamp) is None:
            return type("Result",(),{"kind":"rejected"})()
        self.calls.append(text)
        return type("Result",(),{"kind":"staged"})()

class VoiceTests(unittest.TestCase):
    def test_exact_wake(self):
        self.assertTrue(is_wake("يا هِيفو"))
        for value in ("افتح المفكرة","مش يا هيفو","يا هيفو افتح المفكرة","قال يا هيفو",None):
            self.assertFalse(is_wake(value))
    def test_wake_prefix_extracts_only_the_remainder(self):
        self.assertEqual(split_wake_command("يا هيفو"), "")
        self.assertEqual(split_wake_command("يا هِيفو انزل تحت"), "انزل تحت")
        self.assertIsNone(split_wake_command("قال يا هيفو انزل تحت"))
        self.assertIsNone(split_wake_command("مش يا هيفو انزل تحت"))
        self.assertEqual(split_wake_command("يا هيفو مش انزل تحت"), "مش انزل تحت")
    def test_sleep(self):
        self.assertTrue(is_sleep("يا هيفو نام"))
        self.assertFalse(is_sleep("متنامش"))
    def test_wake_and_idle(self):
        s=VoiceSession()
        self.assertEqual(s.state,"off")
        s.enable()
        self.assertIsNone(s.consume("standby","audio:routed:session-ignore",1))
        self.assertEqual(s.consume("standby","audio:routed:session-wake",2),"wake")
        self.assertEqual(s.state,"active")
        s.consume("active","audio:routed:staged",8)
        self.assertEqual(s.deadline,38)
        self.assertEqual(s.consume("active","audio:rejected:no-voice-activity",39),"sleep")
        self.assertEqual(s.state,"standby")
    def test_combined_wake_outcome_enters_active_session(self):
        s=VoiceSession(); s.enable()
        self.assertEqual(s.consume("standby","audio:routed:session-wake-command",4),"wake-command")
        self.assertEqual(s.state,"active")
        self.assertEqual(s.deadline,34)
    def test_fault_and_stale(self):
        s=VoiceSession(); s.enable()
        self.assertIsNone(s.consume("active","audio:routed:session-sleep",1))
        self.assertEqual(s.consume("standby","audio:failed:test",2),"fault")
        self.assertEqual(s.state,"off")
    def worker(self,role,text,source=None):
        source=source or Source()
        dispatcher=Dispatcher(source)
        recognizers=[]
        class Recognizer:
            def __init__(self,*args): self.blocks=[]; recognizers.append(self)
            def AcceptWaveform(self,pcm): self.blocks.append(pcm); return False
            def FinalResult(self): return json.dumps({"text":text})
        fake=type("Vosk",(),{"KaldiRecognizer":Recognizer})
        worker=_AudioWorker(lambda:source,dispatcher,queue.Queue(),auto_end=True,session_role=role)
        with patch("multimodal_assistant.desktop_app._load_local_vosk_model",return_value=(fake,object())):
            worker._run()
        self.assertTrue(source.closed)
        return worker,dispatcher,recognizers
    def test_standby_never_routes_commands(self):
        w,d,rs=self.worker("standby","افتح المفكرة")
        self.assertEqual(w.session_outcome,"audio:routed:session-ignore")
        self.assertEqual(d.calls,[])
        self.assertEqual(len(rs[0].blocks[0]),6400)
        self.assertEqual(rs[0].blocks[0],bytes(6400))
    def test_wake_capture(self):
        w,d,_=self.worker("standby","يا هيفو")
        self.assertEqual(w.session_outcome,"audio:routed:session-wake")
        self.assertFalse(d.calls)
    def test_combined_wake_and_allowlisted_command_routes_only_command(self):
        w,d,_=self.worker("standby","يا هيفو انزل تحت")
        self.assertEqual(w.session_outcome,"audio:routed:session-wake-command")
        self.assertEqual(d.calls,["انزل تحت"])
        self.assertEqual(w.last_transcript,"يا هيفو انزل تحت")
    def test_combined_wake_with_ambiguous_or_negated_command_does_not_route(self):
        for text in ("يا هيفو اعمل سكرول", "يا هيفو مش انزل تحت"):
            with self.subTest(text=text):
                w,d,_=self.worker("standby",text)
                self.assertEqual(w.session_outcome,"audio:routed:session-wake-clarify")
                self.assertEqual(d.calls,[])
    def test_no_decoder_on_silence(self):
        w,d,rs=self.worker("standby","يا هيفو",Source(False))
        self.assertFalse(rs)
        self.assertFalse(d.calls)
        self.assertEqual(w.session_outcome,"audio:failed:unexpected-microphone-end")
    def test_active_routes(self):
        w,d,_=self.worker("active","انزل تحت")
        self.assertEqual(w.session_outcome,"audio:routed:staged")
        self.assertEqual(d.calls,["انزل تحت"])
    def test_active_sleep_never_dispatches(self):
        w,d,_=self.worker("active","نام")
        self.assertEqual(w.session_outcome,"audio:routed:session-sleep")
        self.assertFalse(d.calls)
    def test_failed_close_prevents_wake(self):
        w,d,_=self.worker("standby","يا هيفو",Source(close_ok=False))
        self.assertEqual(w.session_outcome,"audio:cleanup-failed")
        self.assertTrue(w.cleanup_failed)
        self.assertFalse(d.calls)
    def test_active_silence_is_not_a_request_for_feedback(self):
        source=Source(False); source.frames=[0]*40
        w,d,_=self.worker("active","انزل تحت",source)
        self.assertEqual(w.session_outcome,"audio:rejected:no-voice-activity")
        self.assertFalse(d.calls)
        self.assertNotIn("audio:rejected:no-voice-activity",list(w._events.queue))
