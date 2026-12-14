import queue
import time
import unittest
from unittest.mock import MagicMock
from multimodal_assistant.desktop_app import AssistantDesktopApp, _preview_ppm
from multimodal_assistant.desktop_control import DesktopSession, DesktopAction, parse_desktop
from multimodal_assistant.gestures import GestureIntent, GestureIntentKind, ScrollDirection, GestureInterpreter
from test_release_audit import Backend
from test_gestures import hand_sample

class SessionAudit(unittest.TestCase):
    def setUp(self):
        self.now=100.0
        self.b=Backend()
        self.s=DesktopSession(self.b,lambda:self.now)
        self.s.enable(True)
    def gesture(self,kind,**kw):
        return self.s.gesture(GestureIntent(kind,self.now,**kw),"scroll")
    def point(self):
        self.s.gesture(GestureIntent(GestureIntentKind.MOVE_CURSOR,self.now,x=.4,y=.5),"scroll",True)
        return self.s.pump()
    def test_directional_media_cannot_toggle(self):
        for phrase in ("وقف الفيديو","شغل الفيديو"):
            self.assertEqual(self.s.text(phrase,"audio").message,"playback-state-unknown-use-explicit-toggle")
            self.assertIsNone(self.s.pump())
        self.assertFalse(self.b.calls)
        self.assertEqual(parse_desktop("تشغيل أو إيقاف الفيديو"),DesktopAction("media"))
        self.assertEqual(self.s.text("تشغيل أو إيقاف الفيديو","audio").kind,"staged")
    def test_gesture_confirmation_cannot_execute_after_tracking_loss(self):
        self.s.text("اقفل دي","audio")
        self.now+=2
        self.gesture(GestureIntentKind.SCROLL,direction=ScrollDirection.DOWN)
        self.gesture(GestureIntentKind.LEFT_CLICK)
        self.s.cancel_gesture()
        self.assertIsNone(self.s.pump())
        self.assertFalse(self.b.calls)
    def test_hybrid_action_cancelled_on_camera_pause(self):
        self.point()
        self.s.text("اضغط","audio",True)
        self.s.cancel_gesture()
        self.assertIsNone(self.s.pump())
        self.assertEqual(len(self.b.calls),1)
    def test_no_hand_does_not_cancel_valid_hybrid_audio(self):
        self.point()
        self.s.text("اضغط","audio",True)
        self.s.cancel_gesture(clear_selection=False)
        self.assertEqual(self.s.pump().kind,"sent")
    def test_no_hand_cancels_gesture_origin_close(self):
        self.s._offer(DesktopAction("close"),"gesture")
        self.s.cancel_gesture(clear_selection=False)
        self.assertIsNone(self.s.confirm)
    def test_reset_clears_cursor_confirmation_and_palette(self):
        self.point()
        self.s.palette=True
        self.s.confirm_gesture=True
        self.s.reset_transient()
        self.assertIsNone(self.s.selected)
        self.assertIsNone(self.s.selected_cursor)
        self.assertFalse(self.s.palette)
        self.assertFalse(self.s.confirm_gesture)
    def test_unreadable_cursor_cannot_arm_hybrid(self):
        self.b.cursor_position=lambda:None
        self.assertEqual(self.point().message,"cursor-readback-unavailable")
        self.assertIsNone(self.s.selected)
    def test_full_pose_confirmation_requires_neutral_rearm(self):
        session=self.s
        class Sink:
            def emit(self,intent):
                session.gesture(intent,"scroll")
        interpreter=GestureInterpreter(Sink(),clock=lambda:self.now)
        interpreter.activate()
        self.s.text("اقفل دي","audio")
        self.now+=2
        def feed(pose,**kw):
            self.now+=.1
            interpreter.process(hand_sample(self.now,pose,**kw))
        feed("open")
        feed("scroll",wrist_y=.6)
        feed("scroll",wrist_y=.76)
        self.assertTrue(self.s.confirm_gesture)
        feed("pinch",pinch_distance=.02)
        self.assertIsNone(self.s.pump())
        feed("open")
        feed("pinch",pinch_distance=.02)
        self.assertEqual(self.s.pump().kind,"sent")
        self.assertEqual(self.b.calls[-1][0],DesktopAction("close"))

class PreviewSpeechAudit(unittest.TestCase):
    def test_ppm_header_real_newlines(self):
        rgb=bytes([255,0,0])*2
        self.assertEqual(_preview_ppm(rgb,2,1),b"P6\n2 1\n255\n"+rgb)
    def test_ppm_rejects_truncated_data(self):
        with self.assertRaises(ValueError):
            _preview_ppm(b"abc",2,1)
    def test_finished_tts_enforces_quiet_interval_before_next_mic(self):
        app=object.__new__(AssistantDesktopApp)
        app._speech=MagicMock()
        app._speech.poll.return_value=0
        app._speech.busy=False
        app._speech_enabled=MagicMock()
        app._speech_enabled.get.return_value=True
        app._speech_status=MagicMock()
        app._speech_pending=None
        app._speech_quiet_until=0
        self.assertTrue(app._speech_blocks_audio())
        self.assertGreater(app._speech_quiet_until,time.monotonic())
        app._speech.poll.return_value=None
        app._speech_quiet_until=0
        self.assertFalse(app._speech_blocks_audio())
