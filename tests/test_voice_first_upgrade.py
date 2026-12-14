import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock
import wave
from multimodal_assistant.voice_memory import VoiceMemory
from multimodal_assistant.spoken_feedback import LocalSpeech, PROMPTS
from multimodal_assistant.device_index import discover_shortcuts
from multimodal_assistant.application_controller import ApplicationController
from multimodal_assistant.desktop_app import AssistantDesktopApp
from multimodal_assistant.voice_session import VoiceSession

class VoiceFirstTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
    def test_memory_lazy_and_persistent(self):
        path=self.root/'memory.db'; m=VoiceMemory(path)
        self.assertFalse(path.exists())
        with self.assertRaises(ValueError): m.save('افتح برنامج الشغل','افتح كروم')
        m.save('افتح برنامج الشغل','افتح كروم',confirmed=True)
        self.assertEqual(VoiceMemory(path).resolve('افتح برنامج الشغل'),'افتح كروم')
        m.delete('افتح برنامج الشغل'); self.assertEqual(VoiceMemory(path).entries(),[])
        m.save('برنامج الشغل','افتح كروم',confirmed=True); m.clear()
        self.assertEqual(VoiceMemory(path).entries(),[])
    def test_negated_reserved_and_conflicting_aliases_reject(self):
        m=VoiceMemory(self.root/'memory.db')
        for phrase in ('مش انزل','متنزلش','وقف','ايوه','يا هيفو','نام','افتح','القائمة','انزل تحت','افتح كروم','احذف ملف','"انزل"'):
            with self.subTest(phrase=phrase), self.assertRaises(ValueError):
                m.save(phrase,'انزل تحت',confirmed=True)
        with self.assertRaises(ValueError): m.save('برنامج الشغل','اقفل',confirmed=True)
        self.assertEqual(m.resolve('مش انزل تحت شوية'),'مش انزل تحت شوية')
        self.assertEqual(m.resolve('انزل تحت شوية'),'انزل تحت')
        self.assertEqual(m.resolve('اعمل سكرول'),'اعمل سكرول')
    def test_memory_integrates_with_controller_and_existing_action(self):
        from test_application_controller import ApplicationControllerTests
        case=ApplicationControllerTests(); case.setUp()
        m=VoiceMemory(self.root/'memory.db')
        m.save('نزل الصفحة','انزل تحت',confirmed=True)
        case.app.memory=m
        result=case.app.submit_text('نزل الصفحة',source='audio')
        self.assertEqual(result.kind,'staged')
        self.assertEqual(case.app.pending_action,'scroll_down')
        case.now+=.3
        self.assertEqual(case.app.tick()[0].status.value,'succeeded')
        self.assertEqual(case.app.submit_text('مش نزل الصفحة',source='audio').kind,'rejected')
    def test_cached_prompt_is_bounded_and_selected(self):
        voice=LocalSpeech(cache_dir=self.root)
        key='wake'; p=self.root/(key+'-'+hashlib.sha256(PROMPTS[key].encode()).hexdigest()[:16]+'.wav')
        self.assertIsNone(voice.cached_prompt(key))
        p.write_bytes(b'invalid'); self.assertIsNone(voice.cached_prompt(key))
        with wave.open(str(p),'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(b'\0\1'*2400)
        self.assertEqual(voice.cached_prompt(key),p.resolve())
        proc=MagicMock();proc.poll.return_value=None
        with patch('multimodal_assistant.spoken_feedback.os.name','nt'), patch('multimodal_assistant.spoken_feedback.subprocess.Popen',return_value=proc) as spawn:
            self.assertTrue(voice.speak(key)); self.assertEqual(voice.backend_name,'Kemetone (cached)')
            self.assertIn(str(p.resolve()),spawn.call_args.args[0]); voice.stop()
    def test_start_menu_inventory_no_execution(self):
        (self.root/'Example.lnk').write_text('not an executable')
        (self.root/'ignored.exe').write_text('nothing')
        (self.root/'nested').mkdir(); (self.root/'nested'/'Other.LNK').write_text('nothing')
        self.assertEqual(discover_shortcuts([self.root]),('Example','Other'))
    def test_combined_wake_allows_feedback_but_ordinary_standby_does_not(self):
        app=object.__new__(AssistantDesktopApp); app._voice_session=VoiceSession();app._voice_session.enable()
        app._speech_enabled=MagicMock();app._speech_enabled.get.return_value=True
        app.controller=MagicMock();app.controller.stopped=False
        app._speech_pending=None;app._audio=MagicMock();app._audio.cleanup_failed=False
        app._audio.session_role='standby';app._audio.wake_accepted=False
        app._queue_speech('done');self.assertIsNone(app._speech_pending)
        app._audio.wake_accepted=True;app._queue_speech('done');self.assertEqual(app._speech_pending,'done')
    def test_benchmark_wake_policy_and_word_error(self):
        import importlib.util
        path=Path(__file__).resolve().parents[1]/'scripts'/'compare_live_asr.py'
        spec=importlib.util.spec_from_file_location('asr_benchmark',path)
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        self.assertTrue(m.metrics('يا هيفو','يا هيفو')['observed_wake'])
        self.assertFalse(m.metrics('يا هيفو انزل تحت','انزل تحت')['observed_wake'])
        self.assertEqual(m.metrics('يا هيفو انزل تحت','انزل تحت')['word_errors'],2)
        self.assertFalse(m.metrics('مش يا هيفو','مش يا هيفو')['observed_wake'])
