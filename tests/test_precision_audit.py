"""Reproducers for source isolation, speech dialogue identity and wake safety."""
import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from multimodal_assistant.desktop_app import AssistantDesktopApp, _AudioWorker
from multimodal_assistant.voice_memory import VoiceMemory
from multimodal_assistant.voice_session import VoiceSession


class PrecisionAuditTests(unittest.TestCase):
    def setUp(self):
        from test_application_controller import ApplicationControllerTests
        self.fixture = ApplicationControllerTests()
        self.fixture.setUp()
        self.c = self.fixture.app
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.c.memory = VoiceMemory(Path(td.name)/'memory.db')

    def say(self, text, source='typed'):
        return self.c.submit_text(text, source=source)

    def speech_app(self):
        app = AssistantDesktopApp.__new__(AssistantDesktopApp)
        app.controller = self.c
        app._audio = None
        app._voice_session = VoiceSession()
        app._speech_enabled = MagicMock()
        app._speech_enabled.get.return_value = True
        app._speech = MagicMock()
        app._speech.busy = False
        app._speech.awaiting_poll = False
        app._speech.neural_configured = False
        app._speech_pending = None
        app._poll_speech = MagicMock()
        app._speech_status = MagicMock()
        return app

    def test_wav_cannot_expand_private_alias_or_builtin_paraphrase(self):
        self.c.memory.save('زحزح الورقة', 'انزل تحت', confirmed=True)
        for phrase in ('زحزح الورقة', 'انزل تحت شوية'):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.say(phrase, 'wav').kind, 'rejected')
                self.assertIsNone(self.c.pending_action)
        self.assertEqual(self.say('زحزح الورقة', 'audio').kind, 'staged')
        self.fixture.now += .3
        self.assertEqual(self.c.tick()[0].status.value, 'succeeded')
        self.assertEqual(self.say('انزل تحت', 'wav').kind, 'staged')

    def test_old_memory_question_cannot_be_rebound_to_new_proposal(self):
        app = self.speech_app()
        self.assertEqual(self.say('احفظ زحزح الورقة بمعنى انزل تحت').kind,'memory_proposed')
        app._queue_speech('memory_confirm')
        self.say('الغاء')
        self.assertEqual(self.say('احفظ حرك الورق بمعنى اطلع فوق').kind,'memory_proposed')
        p = self.c.memory_proposal
        app._pump_speech()
        app._speech.speak.assert_not_called()
        app._speech.speak_text.assert_not_called()
        self.assertIs(self.c.memory_proposal,p)

    def test_consumed_direction_question_is_not_spoken(self):
        app = self.speech_app()
        self.assertEqual(self.say('اعمل سكرول').kind,'direction_required')
        app._queue_speech('scroll_direction')
        self.assertEqual(self.say('لتحت').kind,'staged')
        app._pump_speech()
        app._speech.speak.assert_not_called()

    def test_current_question_is_still_spoken_and_extended(self):
        app = self.speech_app()
        self.assertEqual(self.say('اعمل سكرول').kind,'direction_required')
        app._queue_speech('scroll_direction')
        app._pump_speech()
        app._speech.speak.assert_called_once_with('scroll_direction')
        self.assertGreaterEqual(self.c.correction_pending[1],self.fixture.now+45)

    def test_expired_live_decoded_emergency_stop_retains_priority(self):
        worker = _AudioWorker(lambda: None,self.c,queue.Queue(),session_role='active',session_deadline=1.)
        with patch('multimodal_assistant.desktop_app.time.monotonic',return_value=2.):
            self.assertEqual(worker.dispatch('وقف',timestamp=self.fixture.now).kind,'stopped')
        self.assertTrue(self.c.stopped)

    def test_expired_normal_command_remains_rejected(self):
        worker = _AudioWorker(lambda: None,self.c,queue.Queue(),session_role='active',session_deadline=1.)
        with patch('multimodal_assistant.desktop_app.time.monotonic',return_value=2.):
            self.assertEqual(worker.dispatch('انزل تحت',timestamp=self.fixture.now).kind,'session-expired')
        self.assertIsNone(self.c.pending_action)

    def test_failed_custom_voice_does_not_silently_use_wrong_greeting(self):
        app = self.speech_app()
        self.assertEqual(self.say('ناديني يا سيدي').kind,'profile_saved')
        app._speech.speak_personalized.return_value = False
        app._queue_speech('wake')
        app._pump_speech()
        app._speech.speak_personalized.assert_called_once_with('نعم يا سيدي')
        app._speech.speak.assert_not_called()
        app._speech_status.set.assert_called_with('Local voice unavailable')

    def test_old_worker_question_cannot_attach_to_new_proposal(self):
        worker = _AudioWorker(lambda: None,self.c,queue.Queue(),session_role='active')
        self.assertEqual(worker.dispatch('احفظ زحزح الورقة بمعنى انزل تحت',timestamp=self.fixture.now).kind,'memory_proposed')
        app = self.speech_app(); app._audio = worker
        self.assertTrue(app._audio_feedback_current(worker))
        self.say('الغاء')
        self.assertEqual(self.say('احفظ حرك الورق بمعنى اطلع فوق').kind,'memory_proposed')
        self.assertFalse(app._audio_feedback_current(worker))

    def test_old_close_prompt_not_played_for_new_window(self):
        from test_desktop_control import Fake
        from multimodal_assistant.desktop_control import DesktopSession
        from multimodal_assistant.win_desktop import Window
        backend=Fake();self.c.desktop=DesktopSession(backend,lambda:self.fixture.now)
        self.c.set_desktop_enabled(True)
        app=self.speech_app()
        self.assertEqual(self.say('اقفل دي').kind,'clarification_required')
        app._queue_speech('confirm_close')
        self.say('لا');backend.current=Window(3,4,'edge')
        self.assertEqual(self.say('اقفل دي').kind,'clarification_required')
        app._pump_speech()
        app._speech.speak.assert_not_called()
        self.assertFalse(backend.calls)

    def test_cancelled_worker_cannot_use_emergency_exception(self):
        worker = _AudioWorker(lambda: None,self.c,queue.Queue(),session_role='active',session_deadline=1.)
        worker._stop.set()
        with patch('multimodal_assistant.desktop_app.time.monotonic',return_value=2.):
            self.assertEqual(worker.dispatch('وقف',timestamp=self.fixture.now).kind,'cancelled')
        self.assertFalse(self.c.stopped)

if __name__ == '__main__': unittest.main()
