"""Focused second-review regressions; no microphone, camera, or Windows input."""
import hashlib
import queue
import sqlite3
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch
from multimodal_assistant.voice_memory import VoiceMemory
from multimodal_assistant.desktop_app import AssistantDesktopApp, _AudioWorker
from multimodal_assistant.voice_session import VoiceSession
from multimodal_assistant.spoken_feedback import LocalSpeech, PROMPTS
from multimodal_assistant.application_controller import ApplicationEventResult

class ReauditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)

    def test_memory_recovers_empty_db(self):
        path = self.path/'memory.db'; path.touch()
        m = VoiceMemory(path)
        m.save('نزل الصفحة', 'انزل تحت', confirmed=True)
        self.assertEqual(m.resolve('نزل الصفحة'), 'انزل تحت')

    def test_memory_limit_is_database_wide(self):
        path = self.path/'memory.db'; a = VoiceMemory(path); b = VoiceMemory(path)
        with patch.object(VoiceMemory,'LIMIT',1):
            a.save('نزل الصفحة','انزل تحت',confirmed=True)
            with self.assertRaises(ValueError): b.save('طلع الصفحة','اطلع فوق',confirmed=True)
            b.save('نزل الصفحة','اطلع فوق',confirmed=True)
        self.assertEqual(a.resolve('نزل الصفحة'),'اطلع فوق')
        b.delete('نزل الصفحة')
        self.assertEqual(a.resolve('نزل الصفحة'),'نزل الصفحة')
        self.assertEqual(a.entries(),[])

    def test_memory_rejects_reserved_dialog_and_negative(self):
        m=VoiceMemory(self.path/'memory.db')
        for phrase in ('اختار الاول','اختار التاني','not scroll','never scroll','كروم','المفكرة'):
            with self.subTest(phrase=phrase), self.assertRaises(ValueError):
                m.save(phrase,'انزل تحت',confirmed=True)

    def test_memory_db_error_does_not_replay_cached_alias(self):
        path = self.path/'memory.db'; m=VoiceMemory(path)
        m.save('نزل الصفحة','انزل تحت',confirmed=True)
        with patch.object(m,'_connect',side_effect=sqlite3.DatabaseError('broken')):
            self.assertEqual(m.resolve('نزل الصفحة'),'نزل الصفحة')
            self.assertEqual(m.resolve('انزل شوية'),'انزل تحت')

    def test_active_wake_prefix_can_be_reused(self):
        d=MagicMock(); d.desktop=None; d.dispatch.return_value=ApplicationEventResult('staged','ok')
        w=_AudioWorker(lambda:None,d,queue.Queue(),session_role='active')
        self.assertEqual(w.dispatch('يا هيفو انزل تحت',timestamp=1).kind,'staged')
        d.dispatch.assert_called_once_with('انزل تحت',timestamp=1)
        self.assertEqual(w.dispatch('يا هيفو',timestamp=2).kind,'session-repeat-wake')
        self.assertEqual(d.dispatch.call_count,1)

    def test_standby_sleep_does_not_wake(self):
        d=MagicMock(); d.desktop=None
        w=_AudioWorker(lambda:None,d,queue.Queue(),session_role='standby')
        self.assertEqual(w.dispatch('يا هيفو نام',timestamp=1).kind,'session-ignore')
        d.dispatch.assert_not_called()

    def test_repeat_wake_renews_active_turn(self):
        s=VoiceSession(); s.enable(); s.consume('standby','audio:routed:session-wake',1)
        self.assertEqual(s.consume('active','audio:routed:session-repeat-wake',5),'repeat-wake')
        self.assertEqual(s.deadline,35)

    def test_specific_question_survives_combined_wake(self):
        app=object.__new__(AssistantDesktopApp)
        app._voice_session=VoiceSession(); app._voice_session.enable()
        app.controller=MagicMock(stopped=False); app._audio=MagicMock(running=False,cleanup_failed=False,session_role='standby',session_outcome='audio:routed:session-wake-clarify',reply_key=None)
        app._speech_pending='choose_app'; app._speech_blocks_audio=MagicMock(return_value=True)
        app._queue_speech=MagicMock(); app._voice_session_label=MagicMock()
        app._pump_voice_session()
        app._queue_speech.assert_not_called()
        self.assertEqual(app._speech_pending,'choose_app')

    def test_repeated_specific_question_is_queued_from_turn(self):
        app=object.__new__(AssistantDesktopApp)
        app._voice_session=VoiceSession(); app._voice_session.enable(); app._voice_session.consume('standby','audio:routed:session-wake',time.monotonic())
        app.controller=MagicMock(stopped=False); app._audio=MagicMock(running=False,cleanup_failed=False,session_role='active',session_outcome='audio:routed:clarification_required',reply_key='choose_app')
        app._speech_blocks_audio=MagicMock(return_value=True); app._queue_speech=MagicMock(); app._voice_session_label=MagicMock()
        app._pump_voice_session(); app._queue_speech.assert_called_once_with('choose_app')

    def test_silent_cache_is_rejected(self):
        key='wake'; name=key+'-'+hashlib.sha256(PROMPTS[key].encode()).hexdigest()[:16]+'.wav'
        with wave.open(str(self.path/name),'wb') as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(bytes(4800))
        self.assertIsNone(LocalSpeech(self.path).cached_prompt(key))
