"""Adversarial checks across the old audio, memory and new profile paths."""
import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock
from multimodal_assistant.desktop_app import _AudioWorker, AssistantDesktopApp
from multimodal_assistant.personality import DEFAULT, Personality
from multimodal_assistant.voice_memory import VoiceMemory
from multimodal_assistant.voice_session import VoiceSession
from multimodal_assistant.spoken_feedback import PROMPTS


class PersonalityCounterAuditTests(unittest.TestCase):
    def setUp(self):
        from test_application_controller import ApplicationControllerTests
        self.fixture = ApplicationControllerTests()
        self.fixture.setUp()
        self.controller = self.fixture.app
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.memory = VoiceMemory(Path(td.name) / 'memory.db')
        self.controller.memory = self.memory

    def worker(self, role):
        return _AudioWorker(lambda: None, self.controller, queue.Queue(), session_role=role)

    def say(self, text):
        return self.controller.submit_text(text, source='typed')

    def test_stale_combined_wake_cannot_activate_new_context(self):
        w = self.worker('standby')
        self.assertTrue(self.controller.set_hybrid_targeting(True))
        result = w.dispatch('يا هيفو انزل تحت', timestamp=self.fixture.now)
        self.assertEqual(result.kind, 'cancelled')
        self.assertFalse(w.wake_accepted)
        self.assertIsNone(self.controller.pending_action)
        s = VoiceSession(); s.enable()
        s.consume('standby', 'audio:routed:'+result.kind, self.fixture.now)
        self.assertEqual(s.state, 'standby')

    def test_stale_sleep_cannot_control_new_generation(self):
        w = self.worker('active')
        self.controller.set_hybrid_targeting(True)
        self.assertEqual(w.dispatch('نام', timestamp=self.fixture.now).kind, 'cancelled')

    def test_old_combined_result_cannot_activate_after_dispatch(self):
        w = self.worker('standby')
        self.assertEqual(w.dispatch('يا هيفو انزل تحت', timestamp=self.fixture.now).kind, 'session-wake-command')
        w.session_outcome = 'audio:routed:session-wake-command'
        self.controller.set_hybrid_targeting(True)
        app = AssistantDesktopApp.__new__(AssistantDesktopApp)
        app.controller = self.controller; app._audio = w
        app._voice_session = VoiceSession(); app._voice_session.enable()
        app._speech_pending = None; app._speech_blocks_audio = MagicMock(return_value=True)
        app._voice_session_label = MagicMock(); app._queue_speech = MagicMock()
        app._pump_voice_session()
        self.assertEqual(app._voice_session.state, 'standby')
        app._queue_speech.assert_not_called()

    def test_fresh_profile_change_completion_is_not_discarded(self):
        w = self.worker('standby')
        self.assertEqual(w.dispatch('يا هيفو خلي اسمك سيدة', timestamp=self.fixture.now).kind, 'session-wake-command')
        w.session_outcome = 'audio:routed:session-wake-command'
        app = AssistantDesktopApp.__new__(AssistantDesktopApp)
        app.controller = self.controller; app._audio = w
        app._voice_session = VoiceSession(); app._voice_session.enable()
        app._speech_pending = None; app._speech_blocks_audio = MagicMock(return_value=True)
        app._voice_session_label = MagicMock(); app._queue_speech = MagicMock()
        app._pump_voice_session()
        self.assertEqual(app._voice_session.state, 'active')
        app._queue_speech.assert_called_once_with('profile_saved')

    def test_wake_prefix_alias_conflict_both_insertion_orders(self):
        alias = 'يا سيدة حرك الورق'
        self.memory.save(alias, 'انزل تحت', confirmed=True)
        self.assertEqual(self.say('خلي اسمك سيدة').kind, 'profile_failed')
        self.assertEqual(self.controller.personality, DEFAULT)
        self.memory.delete(alias)
        self.assertEqual(self.say('خلي اسمك سيدة').kind, 'profile_saved')
        with self.assertRaises(ValueError):
            self.memory.save(alias, 'انزل تحت', confirmed=True)
        self.assertEqual(self.memory.entries(), [])

    def test_invisible_preference_words_are_not_accepted(self):
        for field, value in [('address','ــــ'), ('greeting','ــــ'), ('address','يا')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                Personality(**{field:value})

    def test_ui_greeting_and_voice_title_are_consistent(self):
        profile = Personality('هيفو', 'إبراهيم', 'نعم يا أحمد')
        # A direct UI edit must not silently keep two conflicting titles.
        saved = self.memory.save_personality(('replace', profile), confirmed=True)
        self.assertEqual(saved.reply('wake',PROMPTS['wake']), 'نعم يا إبراهيم')
        self.assertEqual(self.memory.personality(), saved)

    def test_queued_audio_feedback_from_old_context_is_ignored(self):
        from multimodal_assistant.desktop_app import _AudioEvent
        w = self.worker('active')
        self.assertEqual(w.dispatch('ازيك',timestamp=self.fixture.now).kind,'social')
        app = AssistantDesktopApp.__new__(AssistantDesktopApp)
        app.controller = self.controller; app._audio = w
        self.assertTrue(app._accept_audio_event(_AudioEvent('audio:routed:social',w)))
        self.controller.set_hybrid_targeting(True)
        self.assertFalse(app._accept_audio_event(_AudioEvent('audio:routed:social',w)))
        self.assertTrue(app._accept_audio_event(_AudioEvent('audio:cleanup-failed',w)))

    def test_queued_speech_is_not_replayed_after_mode_switch(self):
        app = AssistantDesktopApp.__new__(AssistantDesktopApp)
        app.controller = self.controller; app._audio = None
        app._voice_session = VoiceSession(); app._voice_session.enable(); app._voice_session.state = 'active'
        app._speech_enabled = MagicMock(); app._speech_enabled.get.return_value = True
        app._speech = MagicMock(); app._speech.busy = False; app._speech.awaiting_poll = False
        app._speech_pending = None; app._poll_speech = MagicMock(); app._speech_status = MagicMock()
        app._queue_speech('hello')
        self.assertEqual(app._speech_pending,'hello')
        self.controller.set_hybrid_targeting(True)
        app._pump_speech()
        self.assertIsNone(app._speech_pending)
        app._speech.speak.assert_not_called(); app._speech.speak_personalized.assert_not_called()

    def test_legacy_wake_prefix_row_is_preserved_but_not_executed(self):
        import sqlite3
        self.assertEqual(self.say('خلي اسمك سيدة').kind,'profile_saved')
        alias = 'يا سيدة حرك الورق'
        from contextlib import closing
        with closing(sqlite3.connect(self.memory.path)) as db, db:
            db.execute('INSERT INTO aliases VALUES (?,?)',(alias,'انزل تحت'))
        self.assertEqual(self.memory.resolve(alias),alias)
        self.assertIn((alias,'انزل تحت'),self.memory.entries())

    def test_profile_roundtrip_cannot_revive_old_combined_result(self):
        w = self.worker('standby')
        self.assertEqual(w.dispatch('يا هيفو خلي اسمك سيدة',timestamp=self.fixture.now).kind,'session-wake-command')
        w.session_outcome = 'audio:routed:session-wake-command'
        self.say('خلي اسمك هيفو');self.say('خلي اسمك سيدة')
        app = AssistantDesktopApp.__new__(AssistantDesktopApp)
        app.controller = self.controller; app._audio = w
        app._voice_session = VoiceSession(); app._voice_session.enable()
        app._speech_pending = None; app._speech_blocks_audio = MagicMock(return_value=True)
        app._voice_session_label = MagicMock(); app._queue_speech = MagicMock()
        app._pump_voice_session()
        self.assertEqual(app._voice_session.state,'standby')
        app._queue_speech.assert_not_called()
