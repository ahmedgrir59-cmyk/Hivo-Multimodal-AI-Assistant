"""Independent V6 regression tests. No real devices or OS input."""
import time, queue, unittest
from unittest.mock import MagicMock
from multimodal_assistant.desktop_app import _AudioWorker, AssistantDesktopApp
from multimodal_assistant.audio_input import SoundDeviceAudioSource
from test_voice_session import Source, Dispatcher
import test_voice_session as fixture

class DeadlineTests(unittest.TestCase):
    def test_expired_active_capture_cannot_dispatch(self):
        source=Source(); dispatcher=Dispatcher(source); source.close()
        worker=_AudioWorker(lambda:source,dispatcher,queue.Queue(),session_role="active")
        worker.session_deadline=time.monotonic()-1
        result=worker.dispatch("انزل تحت",timestamp=time.monotonic())
        self.assertEqual(result.kind,"session-expired")
        self.assertFalse(dispatcher.calls)
    def test_active_late_speech_not_truncated_by_initial_silence(self):
        source=Source(); source.frames=[0]*30+[5000]*3+[0]*6
        worker,dispatcher,_=fixture.VoiceTests().worker("active","انزل تحت",source)
        self.assertEqual(dispatcher.calls,["انزل تحت"])
    def test_stale_completion_not_consumed_by_new_session(self):
        from multimodal_assistant.voice_session import VoiceSession
        app=AssistantDesktopApp.__new__(AssistantDesktopApp)
        app._voice_session=VoiceSession()
        app._audio=MagicMock(running=False,cleanup_failed=False,session_role="standby",session_outcome="audio:routed:session-wake")
        app.controller=MagicMock(stopped=False)
        app._handsfree_var=MagicMock(); app._handsfree_var.get.return_value=True
        app._speech_enabled=MagicMock(); app._toggle_speech=MagicMock()
        app._voice_session_label=MagicMock(); app._clear_voice_context=MagicMock()
        app._toggle_handsfree()
        self.assertIsNone(app._audio.session_role)
        self.assertEqual(app._voice_session.state,"standby")

class CleanupTests(unittest.TestCase):
    def test_cleanup_failure_sticks_across_repeated_close(self):
        module=MagicMock()
        stream=module.InputStream.return_value
        stream.close.side_effect=RuntimeError("native close failed")
        source=SoundDeviceAudioSource(sounddevice_module=module)
        source.start()
        self.assertFalse(source.close())
        self.assertFalse(source.close())
        with self.assertRaises(RuntimeError):
            source.start()
    def test_start_failure_with_failed_close_not_reported_as_clean(self):
        module=MagicMock()
        stream=module.InputStream.return_value
        stream.start.side_effect=RuntimeError("native start failed")
        stream.close.side_effect=RuntimeError("native close failed")
        source=SoundDeviceAudioSource(sounddevice_module=module)
        with self.assertRaises(RuntimeError):
            source.start()
        self.assertFalse(source.close())

class LifecycleTests(unittest.TestCase):
    def test_expired_worker_never_opens_capture(self):
        from unittest.mock import patch
        factory=MagicMock()
        worker=_AudioWorker(factory,MagicMock(),queue.Queue(),session_role="active",session_deadline=time.monotonic()-1)
        with patch("multimodal_assistant.desktop_app._load_local_vosk_model",return_value=(object(),object())):
            worker._run()
        factory.assert_not_called()
        self.assertEqual(worker.session_outcome,"audio:routed:session-expired")
    def test_expired_state_returns_to_standby(self):
        from multimodal_assistant.voice_session import VoiceSession
        state=VoiceSession(); state.enable()
        state.consume("standby","audio:routed:session-wake",1)
        self.assertEqual(state.consume("active","audio:routed:session-expired",2),"sleep")
        self.assertEqual(state.state,"standby")
