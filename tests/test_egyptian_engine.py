import base64, json, threading, unittest
from types import SimpleNamespace
from unittest.mock import MagicMock,patch
from pathlib import Path
from multimodal_assistant.egyptian_asr_worker import decode
from multimodal_assistant.egyptian_asr import EgyptianRecognizer
from multimodal_assistant.resident_worker import ResidentWorker
from multimodal_assistant.desktop_control import DesktopSession
import test_local_capability as previous

class ASRTests(unittest.TestCase):
    def frame(self,rate=16000,pcm=bytes(32000)):
        return {'rate':rate,'pcm':base64.b64encode(pcm).decode()}
    def model(self,*segments):
        m=MagicMock();m.transcribe.return_value=(iter(segments),None);return m
    def seg(self,text,prob=-.2,no=.1):
        return SimpleNamespace(text=text,avg_logprob=prob,no_speech_prob=no)
    def test_full_transcript_and_question_preserved(self):
        self.assertEqual(decode(self.model(self.seg('افتح المفكرة.')),self.frame()),'افتح المفكرة')
        self.assertEqual(decode(self.model(self.seg('افتح المفكرة؟')),self.frame()),'افتح المفكرة؟')
        self.assertEqual(decode(self.model(self.seg('مش'),self.seg('افتح المفكرة')),self.frame()),'مش افتح المفكرة')
    def test_reject_entire_uncertain_utterance(self):
        self.assertEqual(decode(self.model(self.seg('مش',-2),self.seg('افتح المفكرة')),self.frame()),'')
        self.assertEqual(decode(self.model(self.seg('افتح المفكرة',no=.9)),self.frame()),'')
    def test_malformed_or_oversized(self):
        for frame in [self.frame(8000),self.frame(pcm=b'x'),self.frame(pcm=bytes(256002)),{'rate':16000,'pcm':'?'}]:
            with self.assertRaises(ValueError):decode(self.model(),frame)
    def test_silence(self):self.assertEqual(decode(self.model(),self.frame()),'')
    def test_client_buffer_and_stop(self):
        stop=threading.Event();pool=MagicMock();r=EgyptianRecognizer(Path('.'),Path('python'),16000,stop,pool)
        r.AcceptWaveform(bytes(32000));stop.set();self.assertEqual(json.loads(r.FinalResult())['text'],'');pool.submit.assert_not_called();self.assertFalse(r.data)
        with self.assertRaises(RuntimeError):r.FinalResult()
    def test_client_uses_full_pcm(self):
        stop=threading.Event();pool=MagicMock();req=pool.submit.return_value;req.finished.wait.return_value=True;req.returncode=0;req.value='اختبار'
        r=EgyptianRecognizer(Path('.'),Path('python'),48000,stop,pool);r.AcceptWaveform(bytes(48000*16))
        with patch('multimodal_assistant.egyptian_asr.memory',return_value=(None,8*1024**3,None)):
            self.assertEqual(json.loads(r.FinalResult())['text'],'اختبار')
        self.assertEqual(len(base64.b64decode(pool.submit.call_args.args[2]['pcm'])),48000*16)
    def test_protocol_bound_default_unchanged(self):
        with self.assertRaises(ValueError):ResidentWorker().submit([],{},'x'*17000,1)

class ActionTests(unittest.TestCase):
    setUp=previous.ChatRouting.setUp;say=previous.ChatRouting.say
    def propose(self,code='NOTEPAD'):
        self.c.desktop=DesktopSession(MagicMock(),clock=lambda:self.case.now)
        self.c.desktop.enabled=True
        self.c.chat_epoch+=1
        identity=(self.c.chat_epoch,self.c._audio_generation)
        reply=self.c.offer_model_action(*identity,'عايزك تجهزلي مكان اكتب فيه',code)
        return identity,reply
    def test_natural_request_routes_to_classifier(self):
        from multimodal_assistant.local_chat import semantic_prompt
        self.assertIsNotNone(semantic_prompt("محتاج أكتب شوية ملاحظات في النوت باد"))
        self.assertIsNone(semantic_prompt("محتاج أكتب وبعدين اقفل"))
    def test_requires_consent_and_single_use(self):
        _,reply=self.propose();self.assertIn('نفذ الاقتراح',reply);self.assertIsNone(self.c.desktop.pending)
        self.assertEqual(self.say('نفذ الاقتراح').kind,'staged');self.assertEqual(self.c.desktop.pending[0].name,'open')
        self.assertEqual(self.say('نفذ الاقتراح').kind,'rejected')
    def test_audio_requires_successful_playback(self):
        _,reply=self.propose();self.assertIsNotNone(reply);self.assertEqual(self.say('نفذ الاقتراح','audio').kind,'rejected')
        ident,_=self.propose();self.c.model_action_played(ident);self.assertEqual(self.say('نفذ الاقتراح','audio').kind,'staged')
    def test_recording_and_non_open_cannot_execute(self):
        _,reply=self.propose('DOWN');self.assertIsNone(reply)
        _,reply=self.propose();self.assertIsNotNone(reply);self.assertEqual(self.say('نفذ الاقتراح','wav').kind,'rejected');self.assertIsNone(self.c.desktop.pending)
    def test_stale_capture_and_expiration(self):
        ident,_=self.propose();old=self.c.audio_context();self.c.model_action_played(ident)
        self.assertEqual(self.c.dispatch_captured_audio('نفذ الاقتراح',timestamp=self.case.now,context=old).kind,'rejected')
        self.case.now+=40;self.assertEqual(self.say('نفذ الاقتراح').kind,'rejected');self.assertIsNone(self.c.desktop.pending)
