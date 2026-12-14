import ctypes
import queue
import threading
import unittest
from unittest.mock import patch, MagicMock
from multimodal_assistant.desktop_control import DesktopSession, DesktopAction, DesktopResult
from multimodal_assistant.gestures import GestureIntent, GestureIntentKind, ScrollDirection
from multimodal_assistant.win_desktop import NativeDesktop, Window, _Input
from multimodal_assistant.desktop_app import _AudioWorker
from multimodal_assistant.runtime_metrics import ResourceMonitor
from multimodal_assistant.spoken_feedback import LocalSpeech

class Backend:
    available=True
    def __init__(self):
        self.win=Window(10,20,"chrome")
        self.pos=(100,200)
        self.calls=[]
        self.fail_move=False
    def active(self): return self.win
    def cursor_position(self): return self.pos
    def execute(self, action, target):
        self.calls.append((action,target))
        return DesktopResult("failed","move-failed") if self.fail_move else DesktopResult("succeeded","cursor-position-verified") if action.name=="move" else DesktopResult("sent","unverified")

class AuditDesktop(unittest.TestCase):
    def setUp(self):
        self.now=100.0
        self.b=Backend()
        self.s=DesktopSession(self.b,lambda:self.now)
        self.s.enable(True)
    def gesture(self, kind, **kw):
        return GestureIntent(kind,self.now,**kw)
    def point(self):
        return self.s.gesture(self.gesture(GestureIntentKind.MOVE_CURSOR,x=.4,y=.5),"scroll",True)
    def test_hybrid_requires_verified_move(self):
        self.point()
        self.assertEqual(self.s.text("كبر","audio",True).kind,"rejected")
        self.assertIsNone(self.s.pump())
        self.now+=.1
        self.point()
        self.b.fail_move=True
        self.assertEqual(self.s.pump().kind,"failed")
        self.assertIsNone(self.s.selected)
        self.assertEqual(self.s.text("كبر","audio",True).kind,"rejected")
    def test_voice_prioritized_over_pending_pointer_jitter(self):
        self.point()
        self.s.pump()
        self.now+=.1
        self.point()
        self.assertEqual(self.s.text("كبر","audio",True).kind,"staged")
        self.assertEqual(self.s.pump().kind,"sent")
        self.assertEqual(self.b.calls[-1][0],DesktopAction("zoom",1))
    def test_hybrid_cursor_moved(self):
        self.point()
        self.assertEqual(self.s.pump().kind,"target_selected")
        self.s.text("اضغط","audio",True)
        self.b.pos=(400,500)
        self.assertEqual(self.s.pump().message,"hybrid-cursor-moved")
        self.assertEqual(len(self.b.calls),1)
    def test_hybrid_foreground_changed(self):
        self.point()
        self.s.pump()
        self.s.text("كبر","audio",True)
        self.b.win=Window(33,44,"edge")
        self.assertEqual(self.s.pump().message,"foreground-changed")
        self.assertEqual(len(self.b.calls),1)
    def test_close_gesture_two_distinct_steps(self):
        self.s.text("اقفل دي","audio")
        self.now+=2
        self.s.gesture(self.gesture(GestureIntentKind.SCROLL,direction=ScrollDirection.DOWN),"scroll")
        self.assertTrue(self.s.confirm_gesture)
        self.assertIsNone(self.s.pump())
        self.s.gesture(self.gesture(GestureIntentKind.LEFT_CLICK),"scroll")
        self.assertEqual(self.s.pump().kind,"sent")
    def test_lost_tracking_cancels_selected_yes(self):
        self.s.text("اقفل دي","audio")
        self.now+=2
        self.s.gesture(self.gesture(GestureIntentKind.SCROLL,direction=ScrollDirection.DOWN),"scroll")
        self.s.cancel_gesture()
        self.s.gesture(self.gesture(GestureIntentKind.LEFT_CLICK),"scroll")
        self.assertIsNone(self.s.pump())
    def test_late_gesture_is_rejected(self):
        self.s.gesture(self.gesture(GestureIntentKind.LEFT_CLICK),"scroll")
        self.now+=.6
        self.assertEqual(self.s.pump().message,"stale-gesture-command")
        self.assertFalse(self.b.calls)
    def test_cancel_gesture_preserves_independent_audio(self):
        self.s.text("انزل","audio")
        self.s.cancel_gesture()
        self.assertEqual(self.s.pump().kind,"sent")
    def test_cancel_gesture_drops_pending_move(self):
        self.point()
        self.s.cancel_gesture()
        self.assertIsNone(self.s.pump())

class AuditNative(unittest.TestCase):
    def test_sendinput_windows_layout(self):
        self.assertEqual(ctypes.sizeof(_Input),40 if ctypes.sizeof(ctypes.c_void_p)==8 else 28)
    def test_incomplete_shortcut_is_not_success_and_releases(self):
        native=NativeDesktop()
        win=Window(1,2,"chrome")
        native.active=lambda:win
        native.u=MagicMock()
        native.u.GetAsyncKeyState.return_value=0
        native._send=MagicMock(side_effect=[1,1])
        result=native._keys(win,0x11,0xBB)
        self.assertEqual(result.kind,"failed")
        release=native._send.call_args_list[1].args[0]
        self.assertEqual(len(release),1)
        self.assertEqual(release[0].value.key.vk,0x11)
        self.assertEqual(release[0].value.key.flags,2)

class AuditLifecycle(unittest.TestCase):
    def test_cancel_during_model_load_never_opens_mic(self):
        source=MagicMock()
        entered=threading.Event()
        release=threading.Event()
        def load():
            entered.set()
            release.wait(2)
            return MagicMock(),object()
        worker=_AudioWorker(source,MagicMock(desktop=None),queue.Queue())
        with patch("multimodal_assistant.desktop_app._load_local_vosk_model",side_effect=load):
            worker.start()
            self.assertTrue(entered.wait(1))
            worker.request_stop()
            release.set()
            worker._thread.join(2)
        self.assertFalse(worker.running)
        source.assert_not_called()
    def test_cancelled_dispatch_cannot_route(self):
        controller=MagicMock(desktop=None)
        worker=_AudioWorker(MagicMock(),controller,queue.Queue())
        worker._stop.set()
        self.assertEqual(worker.dispatch("انزل",timestamp=100).kind,"cancelled")
        controller.dispatch.assert_not_called()
    def test_voice_cannot_retarget_after_foreground_change(self):
        desktop=DesktopSession(Backend())
        desktop.enable(True)
        controller=MagicMock(desktop=desktop)
        worker=_AudioWorker(MagicMock(),controller,queue.Queue())
        desktop.backend.win=Window(99,98,"edge")
        self.assertEqual(worker.dispatch("اضغط",timestamp=100).message,"foreground-changed-during-utterance")
        controller.dispatch.assert_not_called()
    def test_profile_reduces_immediately_and_recovers_after_cooldown(self):
        g=1024**3
        m=ResourceMonitor()
        self.assertEqual(m.auto(32*g,12*g,10),"Performance")
        self.assertEqual(m.auto(32*g,12*g,95),"Eco")
        self.assertEqual(m.auto(32*g,12*g,5),"Eco")
        m.changed-=31
        self.assertEqual(m.auto(32*g,12*g,5),"Performance")
    def test_tts_hung_process_is_killed(self):
        voice=LocalSpeech()
        voice._process=MagicMock()
        voice._process.poll.return_value=None
        voice._started=0
        with patch("multimodal_assistant.spoken_feedback.time.monotonic",return_value=13):
            voice.poll()
        voice._process.kill.assert_called_once()
