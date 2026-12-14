"""Third review: regressions for silent turns, release faults and local speech."""
import hashlib
import queue
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch
from multimodal_assistant.desktop_app import AssistantDesktopApp, _AudioWorker
from multimodal_assistant.voice_session import VoiceSession, is_sleep
from multimodal_assistant.voice_memory import VoiceMemory
from multimodal_assistant.spoken_feedback import LocalSpeech, PROMPTS
from test_desktop_app_workers import FakeSource, FakeVosk, RecordingDispatcher

class R3Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); self.path=Path(tmp.name)

    def test_prefixed_sleep_variants_never_dispatch(self):
        for text in ('يا هيفو ارجع للاستعداد','يا هيفو وضع الاستعداد','يا هيفو نام يا هيفو'):
            with self.subTest(text=text):
                d=MagicMock(); d.desktop=None
                w=_AudioWorker(lambda:None,d,queue.Queue(),session_role='active')
                self.assertTrue(is_sleep(text))
                self.assertEqual(w.dispatch(text,timestamp=1).kind,'session-sleep')
                d.dispatch.assert_not_called()

    def test_close_exception_is_latched_even_if_second_close_succeeds(self):
        src=FakeSource(); src.close=MagicMock(side_effect=[RuntimeError('close failed'),True])
        d=RecordingDispatcher(src); w=_AudioWorker(lambda:src,d,queue.Queue())
        with patch('multimodal_assistant.desktop_app._load_local_vosk_model',return_value=(FakeVosk,object())):
            w._run()
        self.assertTrue(w.cleanup_failed)
        self.assertFalse(d.calls)

    def test_more_negative_aliases_rejected(self):
        m=VoiceMemory(self.path/'memory.db')
        for text in ('لن انزل','لم اطلب النزول','ليس نزول','بدون تمرير','دون تمرير','غير مسموح'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                m.save(text,'انزل تحت',confirmed=True)

    def test_isolated_impulse_is_not_a_valid_cached_voice(self):
        key='wake'; path=self.path/(key+'-'+hashlib.sha256(PROMPTS[key].encode()).hexdigest()[:16]+'.wav')
        with wave.open(str(path),'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
            w.writeframes(b'\xff\x7f'+bytes(4798))
        self.assertIsNone(LocalSpeech(self.path).cached_prompt(key))

    def test_cached_playback_failure_retries_fallback_once(self):
        v=LocalSpeech(); cached=MagicMock(); cached.poll.return_value=1
        fallback=MagicMock(); fallback.poll.return_value=None
        with patch('multimodal_assistant.spoken_feedback.os.name','nt'), patch.object(v,'cached_prompt',return_value=self.path/'cached.wav'), patch('multimodal_assistant.spoken_feedback.subprocess.Popen',side_effect=[cached,fallback]) as spawn:
            self.assertTrue(v.speak('wake'))
            self.assertIsNone(v.poll())
            self.assertTrue(v.busy)
            self.assertEqual(v.backend_name,'Windows voice (fallback)')
            fallback.poll.return_value=0
            self.assertEqual(v.poll(),0)
            self.assertEqual(spawn.call_count,2)

    def test_stop_never_starts_fallback(self):
        v=LocalSpeech(); cached=MagicMock(); cached.poll.return_value=None
        with patch('multimodal_assistant.spoken_feedback.os.name','nt'), patch.object(v,'cached_prompt',return_value=self.path/'cached.wav'), patch('multimodal_assistant.spoken_feedback.subprocess.Popen',return_value=cached) as spawn:
            self.assertTrue(v.speak('wake')); v.stop(); cached.poll.return_value=1
            self.assertEqual(v.poll(),1); self.assertEqual(spawn.call_count,1)

    def test_active_rejection_feedback_survives_full_diagnostic_queue(self):
        app=object.__new__(AssistantDesktopApp)
        app._voice_session=VoiceSession(); app._voice_session.enable(); app._voice_session.consume('standby','audio:routed:session-wake',time.monotonic())
        app.controller=MagicMock(stopped=False)
        app._audio=MagicMock(running=False,cleanup_failed=False,session_role='active',session_outcome='audio:routed:rejected',reply_key=None)
        app._speech_pending=None; app._speech_blocks_audio=MagicMock(return_value=True); app._queue_speech=MagicMock(); app._voice_session_label=MagicMock()
        app._pump_voice_session(); app._queue_speech.assert_called_once_with('unknown')

    def test_sleep_is_not_counted_as_wake_in_benchmark(self):
        import importlib.util
        path=Path(__file__).resolve().parents[1]/'scripts'/'compare_live_asr.py'
        spec=importlib.util.spec_from_file_location('asr_benchmark_r3',path)
        m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        self.assertFalse(m.metrics('يا هيفو نام','يا هيفو نام')['observed_wake'])
        self.assertFalse(m.metrics('يا هيفو نام','يا هيفو نام')['expected_wake'])

    def test_process_exiting_between_poll_and_busy_still_blocks_microphone(self):
        v=LocalSpeech(); proc=MagicMock(); proc.poll.side_effect=[None,0,0,0,0]
        v._process=proc; v._started=time.monotonic()
        app=object.__new__(AssistantDesktopApp); app._speech=v
        app._speech_enabled=MagicMock(); app._speech_status=MagicMock()
        app._speech_pending=None; app._speech_quiet_until=0
        self.assertTrue(app._speech_blocks_audio())
        self.assertTrue(app._speech_blocks_audio())
        self.assertIsNone(v._process)
