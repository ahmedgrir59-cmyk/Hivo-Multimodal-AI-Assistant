import json
import queue
import time
import unittest
from unittest.mock import patch, MagicMock
from multimodal_assistant.voice_session import VoiceSession, split_wake_command
from multimodal_assistant.desktop_app import _AudioWorker, AssistantDesktopApp
from multimodal_assistant.audio_input import AudioChunk, AudioReadKind, AudioReadResult
from test_voice_session import Source, Dispatcher

class SimpleVoiceTests(unittest.TestCase):
    def test_direct_session_survives_silence_and_renews(self):
        s=VoiceSession();s.enable();s.activate(10,continuous=True)
        self.assertEqual(s.state,'active');self.assertEqual(s.deadline,float('inf'))
        self.assertIsNone(s.consume('active','audio:rejected:no-voice-activity',1000))
        s.renew(2000);self.assertEqual(s.deadline,float('inf'))
        self.assertEqual(s.consume('active','audio:routed:session-sleep',2001),'sleep')
        self.assertEqual(s.state,'standby');self.assertFalse(s.continuous)
        self.assertEqual(s.consume('standby','audio:routed:session-wake',2002),'wake')
        self.assertEqual(s.deadline,2032)
    def test_direct_capture_does_not_restart_after_seven_seconds_silence(self):
        source=Source();source.frames=[0]*70+[5000]*3+[0]*6
        d=Dispatcher(source)
        class Recognizer:
            def __init__(self,*args):pass
            def AcceptWaveform(self,pcm):return False
            def FinalResult(self):return json.dumps({'text':'انزل تحت'})
        fake=type('Vosk',(),{'KaldiRecognizer':Recognizer})
        w=_AudioWorker(lambda:source,d,queue.Queue(),auto_end=True,session_role='active',session_deadline=float('inf'))
        with patch('multimodal_assistant.desktop_app._load_local_vosk_model',return_value=(fake,object())):w._run()
        self.assertEqual(w.session_outcome,'audio:routed:staged');self.assertEqual(d.calls,['انزل تحت']);self.assertTrue(source.closed);self.assertFalse(w.listening)
    def test_wake_variants_do_not_authorize_command_tails(self):
        self.assertEqual(split_wake_command('ياهيفو'),'')
        self.assertEqual(split_wake_command('يا هيفوا'),'')
        for text in ('يا هيفوا افتح المفكرة','ياهيفو افتح المفكرة','مش يا هيفوا','قال يا هيفو','يا هيفوا نام'):
            self.assertIsNone(split_wake_command(text))
        self.assertIsNone(split_wake_command('يا هيفوا','مساعد'))
    def test_standby_miss_visible_without_speech_or_queued_event(self):
        a=object.__new__(AssistantDesktopApp);a._voice_session=VoiceSession();a._voice_session.enable()
        a.controller=MagicMock(stopped=False);a._audio=MagicMock(running=False,cleanup_failed=False,session_role='standby',session_outcome='audio:routed:session-ignore')
        a._wake_notice='';a._wake_misses=0;a._audio_diagnostic_var=MagicMock();a._voice_session_label=MagicMock();a._chat_blocks_audio=MagicMock(return_value=True);a._queue_speech=MagicMock()
        a._pump_voice_session();self.assertEqual(a._wake_misses,1);self.assertIn('النداء',a._wake_notice);a._queue_speech.assert_not_called();self.assertIsNone(a._audio.session_role)
    def test_common_egyptian_greeting_is_not_rejected(self):
        from multimodal_assistant.personality import social_reply
        for text in ("إزيك عامل إيه؟", "إزيك عاملة إيه", "إزيك عامله إيه"):
            self.assertEqual(social_reply(text), "hello")
    def test_typed_feedback_allowed_in_standby_not_ambient(self):
        a=object.__new__(AssistantDesktopApp);a._voice_session=VoiceSession();a._voice_session.enable();a.controller=MagicMock(stopped=False);a._audio=None;a._speech_enabled=MagicMock();a._speech_enabled.get.return_value=True;a._speech_pending=None
        a._queue_speech('hello');self.assertIsNone(a._speech_pending)
        a._queue_speech('hello',typed=True);self.assertEqual(a._speech_pending,'hello')
