"""Personality preferences use the original controller and speech guards."""
import os, queue, sqlite3, tempfile, time, unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from multimodal_assistant.personality import Personality, DEFAULT, preference_request
from multimodal_assistant.voice_memory import VoiceMemory
from multimodal_assistant.voice_session import split_wake_command, is_sleep, would_wake
from multimodal_assistant.desktop_app import _AudioWorker
from multimodal_assistant.spoken_feedback import LocalSpeech, PROMPTS

class PersonalityTests(unittest.TestCase):
    def setUp(self):
        from test_application_controller import ApplicationControllerTests
        self.case=ApplicationControllerTests();self.case.setUp();self.app=self.case.app
        td=tempfile.TemporaryDirectory();self.addCleanup(td.cleanup)
        self.db=Path(td.name)/'memory.sqlite3';self.app.memory=VoiceMemory(self.db)
    def say(self,text,source='typed'):
        return self.app.submit_text(text,source=source)
    def worker(self, role='standby', kind='audio'):
        return _AudioWorker(lambda:None,self.app,queue.Queue(),session_role=role,source_kind=kind)
    def test_default_response_is_yes(self):
        self.assertEqual(DEFAULT.reply('wake',PROMPTS['wake']),'نعم')
        self.assertEqual(PROMPTS['wake'],'نعم')
        self.assertFalse(self.db.exists())
    def test_direct_personalization_persists_and_never_executes(self):
        for phrase in ('خلي اسمك سيدة','ناديني يا أحمد','ردي عليا نعم يا سيدي'):
            self.assertEqual(self.say(phrase,'audio').kind,'profile_saved')
            self.assertIsNone(self.app.pending_action)
        self.assertEqual(self.app.personality,Personality('سيدة','سيدي','نعم'))
        self.assertEqual(VoiceMemory(self.db).personality(),self.app.personality)
        self.assertEqual(self.app.personality.reply('wake',PROMPTS['wake']),'نعم يا سيدي')
        self.assertEqual(self.app.personality.reply('done',PROMPTS['done']),'حاضر يا سيدي، عملت اللي طلبته.')
        self.assertEqual(self.app.tick(),[])
    def test_title_change_replaces_old_title(self):
        self.say('رد عليا نعم يا أحمد');self.say('ناديني يا إبراهيم')
        self.assertEqual(self.app.personality.reply('wake',PROMPTS['wake']),'نعم يا إبراهيم')
    def test_restart_loads_preferences_from_same_sqlite(self):
        self.say('خلي اسمك سيد');self.say('ناديني يا إبراهيم')
        from multimodal_assistant.application_controller import ApplicationController
        fresh=ApplicationController(self.app._target,self.app._router,self.app._surface,self.app._gesture_pipeline,memory=VoiceMemory(self.db))
        self.assertEqual(fresh.personality,Personality('سيد','إبراهيم','نعم'))
    def test_wake_policy_with_name_and_exact_boundary(self):
        self.say('خلي اسمك سيدة')
        for text in ('سيدة','يا سيدة'):
            self.assertEqual(self.worker().dispatch(text,timestamp=self.case.now).kind,'session-wake')
        for text in ('يا هيفو','مش يا سيدة','قال يا سيدة','سيدة انزل تحت','يا سيدةون','يا سيدة نام'):
            self.assertEqual(self.worker().dispatch(text,timestamp=self.case.now).kind,'session-ignore',text)
        self.assertEqual(self.worker().dispatch('يا سيدة انزل تحت',timestamp=self.case.now).kind,'session-wake-command')
        self.assertTrue(is_sleep('نام يا سيدة','سيدة'));self.assertTrue(is_sleep('يا سيدة نام','سيدة'))
        self.assertFalse(would_wake('يا سيدة نام','سيدة'))
    def test_live_wake_change_retires_old_worker(self):
        w=self.worker();self.say('خلي اسمك سيدة')
        self.assertEqual(w.dispatch('يا هيفو',timestamp=self.case.now).kind,'cancelled')
        self.say('خلي اسمك هيفو')
        self.assertEqual(w.dispatch('يا هيفو',timestamp=self.case.now).kind,'cancelled')
    def test_emergency_stop_still_works_after_profile_change(self):
        worker=self.worker(role="active");self.say("خلي اسمك سيدة")
        self.assertEqual(worker.dispatch("وقف",timestamp=self.case.now).kind,"stopped")
        self.assertTrue(self.app.stopped)
    def test_wav_cannot_change_profile_or_wake(self):
        self.assertEqual(self.say('خلي اسمك سيد','wav').kind,'rejected')
        self.assertFalse(self.db.exists())
        self.assertEqual(self.worker(kind='wav').dispatch('يا هيفو',timestamp=self.case.now).kind,'rejected')
    def test_invalid_names_and_control_chars_do_not_mutate(self):
        for text in ('خلي اسمك وقف','خلي اسمك نعم','خلي اسمك انزل','خلي اسمك cmd','خلي اسمك سيدة تانية','ناديني أحمد 123','رد عليا نعم; cmd','رد عليا نعم\nيا أحمد'):
            self.assertNotEqual(self.say(text).kind,'profile_saved',text)
            self.assertEqual(self.app.personality,DEFAULT)
            # Rejected unknown text may legitimately enter the correction flow.
            self.app._correction_candidate=None
    def test_negation_not_preference(self):
        for text in ('مش عايزك تغير اسمك الى سيد','قال ناديني يا أحمد','هل ممكن ناديني يا أحمد'):
            self.assertNotEqual(self.say(text).kind,'profile_saved')
        self.assertEqual(self.app.personality,DEFAULT)
    def test_collisions_with_existing_alias(self):
        self.app.memory.save('سيدة','انزل تحت',confirmed=True)
        self.assertEqual(self.say('خلي اسمك سيدة').kind,'profile_failed')
        self.app.memory.delete('سيدة');self.assertEqual(self.say('خلي اسمك سيدة').kind,'profile_saved')
        for alias in ('سيدة','يا سيدة'):
            with self.assertRaises(ValueError):self.app.memory.save(alias,'انزل تحت',confirmed=True)
    def test_reset_preserves_existing_aliases(self):
        self.app.memory.save('زحزح الورقة','انزل تحت',confirmed=True)
        self.say('ناديني أحمد');self.assertEqual(self.say('امسح تفضيلات الشخصية').kind,'profile_saved')
        self.assertEqual(VoiceMemory(self.db).personality(),DEFAULT)
        self.assertEqual(self.app.memory.resolve('زحزح الورقة'),'انزل تحت')
    def test_storage_failure_keeps_last_confirmed_profile(self):
        self.say('ناديني أحمد');previous=self.app.personality
        self.db.write_bytes(b'corrupt');self.assertEqual(self.say('ناديني إبراهيم').kind,'profile_failed')
        self.assertEqual(self.app.personality,previous)
    def test_social_is_non_executing_and_only_live(self):
        for phrase,key in (('ازيك','hello'),('شكرا','thanks'),('انت مين','identity')):
            r=self.say(phrase);self.assertEqual((r.kind,r.message),('social',key))
            self.assertEqual(self.say(phrase,'wav').kind,'rejected')
        self.assertEqual(self.app.tick(),[])
    def test_pending_action_blocks_personalization(self):
        self.assertEqual(self.say('انزل تحت').kind,'staged')
        self.assertEqual(self.say('ناديني يا أحمد').kind,'rejected')
        self.assertFalse(self.db.exists())
    def test_concurrent_different_field_updates_are_not_lost(self):
        from concurrent.futures import ThreadPoolExecutor
        def write(request):
            return VoiceMemory(self.db).save_personality(request,confirmed=True)
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(write,[('name','سيد'),('address','أحمد')]))
        self.assertEqual(VoiceMemory(self.db).personality(),Personality('سيد','أحمد','نعم'))

class VoiceResourceTests(unittest.TestCase):
    def test_budget(self):
        from multimodal_assistant.runtime_metrics import voice_cpu_threads,neural_voice_admitted
        self.assertEqual([voice_cpu_threads(n) for n in (1,2,4,8,32)],[1,1,2,4,4])
        self.assertFalse(neural_voice_admitted(512*1024**2));self.assertTrue(neural_voice_admitted(2*1024**3))
        self.assertTrue(neural_voice_admitted(None))
    def test_personalized_windows_fallback_text_stdin_only(self):
        voice=LocalSpeech();proc=MagicMock();proc.poll.return_value=None
        with patch('multimodal_assistant.spoken_feedback.os.name','nt'), patch.dict(os.environ,{},clear=True),patch('multimodal_assistant.spoken_feedback.subprocess.Popen',return_value=proc) as spawn:
            self.assertFalse(voice.speak_personalized('abc'))
            self.assertTrue(voice.speak_personalized('نعم يا أحمد'))
            self.assertNotIn('نعم يا أحمد',spawn.call_args.args[0]);proc.stdin.write.assert_called_once_with('نعم يا أحمد'.encode())
            self.assertFalse(voice.speak_personalized('نعم يا إبراهيم'))
    def test_personalized_neural_failure_falls_back_once_and_stop_never_restarts(self):
        for stop in (False,True):
            voice=LocalSpeech();proc=MagicMock();proc.poll.return_value=None
            def start(**kw):voice._process=proc;return True
            with patch('multimodal_assistant.spoken_feedback.os.name','nt'),patch.object(LocalSpeech,'neural_configured',True),patch.object(voice,'_start_neural',side_effect=start),patch.object(voice,'_speak_windows_text',return_value=True) as fallback:
                self.assertTrue(voice.speak_personalized('نعم يا سيدي'))
                if stop:voice.stop()
                proc.poll.return_value=1;voice.poll();voice.poll()
                if stop:fallback.assert_not_called()
                else:fallback.assert_called_once_with('نعم يا سيدي')
    def test_low_memory_skips_cold_neural_process(self):
        voice=LocalSpeech()
        with patch('multimodal_assistant.runtime_metrics.memory',return_value=(4*1024**3,512*1024**2,0)),patch('multimodal_assistant.spoken_feedback.subprocess.Popen') as spawn:
            self.assertFalse(voice._start_neural(text='نعم'));spawn.assert_not_called();self.assertTrue(voice._resource_limited)
