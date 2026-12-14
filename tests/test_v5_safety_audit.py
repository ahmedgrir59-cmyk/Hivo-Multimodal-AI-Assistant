"""V5 independent safety regressions: real controller, mocked OS/device effects."""
import os
import queue
import time
import unittest
from unittest.mock import MagicMock, patch

from multimodal_assistant.application_controller import ApplicationController
from multimodal_assistant.contracts import TargetLease
from multimodal_assistant.scroll_surface import AppOwnedScrollSurface
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.desktop_control import DesktopSession, DesktopAction
from multimodal_assistant.desktop_app import _AudioWorker, AssistantDesktopApp
from multimodal_assistant.win_desktop import NativeDesktop, Window
from test_release_audit import Backend
from test_desktop_app_workers import FakeSource, FakeVosk, RecordingDispatcher


class AudioContextTests(unittest.TestCase):
    def setUp(self):
        self.now=100.
        target=TargetLease("v5",os.getpid(),1)
        surface=AppOwnedScrollSurface(target,initial_position=50)
        router=CommandRouter(target,MagicMock(),scroll_surface=surface,dry_run=False,clock=lambda:self.now)
        self.desktop=DesktopSession(Backend(),lambda:self.now)
        self.app=ApplicationController(target,router,surface,MagicMock(),desktop=self.desktop,clock=lambda:self.now)
        self.app.set_desktop_enabled(True)

    def worker(self):
        return _AudioWorker(lambda:None,self.app,queue.Queue())

    def test_reply_recorded_before_close_prompt_cannot_close(self):
        worker=self.worker()
        self.app.submit_text("اقفل دي",source="typed")
        self.assertEqual(worker.dispatch("نعم",timestamp=self.now).message,"audio-context-changed-retry")
        self.assertIsNone(self.desktop.pump())
        self.assertTrue(self.desktop.confirm)

    def test_reply_to_replaced_prompt_cannot_close(self):
        self.app.submit_text("اقفل دي",source="typed")
        worker=self.worker()
        self.app.submit_text("لا",source="typed")
        self.app.submit_text("اقفل دي",source="typed")
        self.assertEqual(worker.dispatch("نعم",timestamp=self.now).kind,"rejected")
        self.assertIsNone(self.desktop.pump())

    def test_fresh_reply_can_confirm(self):
        self.app.submit_text("اقفل دي",source="typed")
        self.assertEqual(self.worker().dispatch("نعم",timestamp=self.now).kind,"staged")
        self.assertEqual(self.desktop.pump().kind,"sent")

    def test_mode_roundtrip_rejects_old_audio(self):
        worker=self.worker()
        self.app.set_hybrid_targeting(True)
        self.app.set_hybrid_targeting(False)
        self.assertEqual(worker.dispatch("انزل",timestamp=self.now).message,"audio-context-changed-retry")
        self.assertIsNone(self.desktop.pump())

    def test_stop_survives_changed_context(self):
        worker=self.worker()
        self.app.set_hybrid_targeting(True)
        self.assertEqual(worker.dispatch("وقف",timestamp=self.now).kind,"stopped")
        self.assertTrue(self.app.stopped)

    def test_new_dialog_does_not_overtake_pending_action(self):
        self.app.submit_text("انزل",source="typed")
        self.assertEqual(self.app.submit_text("افتح",source="typed").kind,"busy")
        self.assertIsNone(self.desktop.ask_app)

    def test_practice_reply_cannot_select_new_dialog(self):
        self.app.set_desktop_enabled(False)
        worker=self.worker()
        self.app.submit_text("انزل تحت",source="typed")
        self.app.submit_text("اطلع فوق",source="audio")
        self.assertEqual(worker.dispatch("الأول",timestamp=self.now).kind,"rejected")
        self.assertTrue(self.app.clarification_options)

    def test_wav_source_is_preserved(self):
        worker=_AudioWorker(lambda:None,self.app,queue.Queue(),source_kind="wav")
        self.assertEqual(worker.dispatch("انزل",timestamp=self.now).kind,"staged")
        self.assertEqual(self.desktop.pending[3],"wav")

class NativeInputTests(unittest.TestCase):
    def test_all_pointer_actions_refuse_physical_drag(self):
        native=NativeDesktop.__new__(NativeDesktop)
        native.available=True
        native.emergency_pressed=lambda:False
        win=Window(10,20,"chrome")
        native.active=lambda:win
        native._bounds=lambda _: (0,0,100,100)
        native._cursor=lambda: (10,10)
        native._point_owned=lambda *a:True
        native.u=MagicMock()
        native.u.GetAsyncKeyState.side_effect=lambda k:0x8000 if k==1 else 0
        for action in (DesktopAction("move",(.5,.5)),DesktopAction("relative",(1,0)),DesktopAction("grid",5)):
            self.assertEqual(native.execute(action,win).message,"release-mouse-buttons-first")
        native.u.SetCursorPos.assert_not_called()

class AudioCleanupTests(unittest.TestCase):
    def test_close_failure_never_dispatches_and_blocks_new_audio(self):
        source=FakeSource()
        source.close=lambda:False
        dispatcher=RecordingDispatcher(source)
        worker=_AudioWorker(lambda:source,dispatcher,queue.Queue())
        with patch("multimodal_assistant.desktop_app._load_local_vosk_model",return_value=(FakeVosk,object())):
            worker.start()
            worker._thread.join(2)
        self.assertFalse(worker.running)
        self.assertTrue(worker.cleanup_failed)
        self.assertEqual(dispatcher.calls,[])
        app=AssistantDesktopApp.__new__(AssistantDesktopApp)
        app.controller=MagicMock(stopped=False)
        app._audio=worker
        app.status=MagicMock()
        self.assertFalse(app._start_audio(lambda:None))
        app._speech=MagicMock(busy=False)
        app._speech_enabled=MagicMock()
        app._speech_enabled.get.return_value=True
        app._speech_pending="done"
        app._poll_speech=lambda:None
        app._pump_speech()
        app._speech.speak.assert_not_called()

class TruncationTests(unittest.TestCase):
    def test_continuous_speech_at_limit_does_not_execute_prefix(self):
        from multimodal_assistant.audio_input import AudioReadResult, AudioReadKind, AudioChunk
        class Continuous(FakeSource):
            def read(self, _):
                return AudioReadResult(AudioReadKind.FRAME,AudioChunk(b"\\x00\\x30"*3200,16000,time.monotonic()))
        source=Continuous()
        dispatcher=RecordingDispatcher(source)
        events=queue.Queue()
        worker=_AudioWorker(lambda:source,dispatcher,events,auto_end=True)
        with patch("multimodal_assistant.desktop_app._load_local_vosk_model",return_value=(FakeVosk,object())):
            worker.start()
            worker._thread.join(2)
        self.assertFalse(worker.running)
        self.assertTrue(source.closed)
        self.assertEqual(dispatcher.calls,[])
        self.assertIn("audio:rejected:utterance-time-limit",list(events.queue))
