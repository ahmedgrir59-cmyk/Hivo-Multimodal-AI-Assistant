import unittest
from multimodal_assistant.desktop_control import DesktopSession, DesktopAction, DesktopResult, parse_desktop
from multimodal_assistant.gestures import GestureIntent, GestureIntentKind, ScrollDirection
from multimodal_assistant.win_desktop import Window
from multimodal_assistant.runtime_metrics import VoiceGate, pcm_rms, ResourceMonitor
import struct

class Fake:
    available=True
    current=Window(1,2,"chrome")
    def active(self): return self.current
    def execute(self,action,target):
        self.calls.append((action,target))
        return DesktopResult("succeeded","cursor-position-verified") if action.name=="move" else DesktopResult("sent","unverified")
    def __init__(self): self.calls=[]

class TestDesktop(unittest.TestCase):
    def setUp(self):
        self.now=100
        self.backend=Fake()
        self.s=DesktopSession(self.backend,lambda:self.now)
        self.s.enable(True)
    def test_parser_rejects_negation_and_shell(self):
        for phrase in ("ما تفتحش كروم","لا اقفل دي","cmd.exe","افتح cmd","افتح كروم واقفل دي"):
            self.assertIsNone(parse_desktop(phrase))
        self.assertEqual(parse_desktop("إفتح جوجل كروم"),DesktopAction("open","chrome"))
    def test_requires_opt_in(self):
        self.s.enable(False)
        self.assertEqual(self.s.text("انزل","typed").kind,"rejected")
        self.assertIsNone(self.s.pump())
    def test_only_pump_effects(self):
        self.assertEqual(self.s.text("انزل تحت","audio").kind,"staged")
        self.assertFalse(self.backend.calls)
        self.assertEqual(self.s.pump().kind,"sent")
        self.assertEqual(self.backend.calls[0][0],DesktopAction("scroll",2))
    def test_foreground_change(self):
        self.s.text("اضغط","typed")
        self.backend.current=Window(3,4,"edge")
        self.assertEqual(self.s.pump().message,"foreground-changed")
        self.assertFalse(self.backend.calls)
    def test_close_confirmation(self):
        self.assertEqual(self.s.text("اقفل دي","audio").kind,"clarification_required")
        self.assertIsNone(self.s.pump())
        self.assertEqual(self.s.text("نعم","audio").kind,"staged")
        self.assertEqual(self.s.pump().kind,"sent")
    def test_close_cancel(self):
        self.s.text("اقفل دي","audio")
        self.assertEqual(self.s.text("لا","audio").kind,"cancelled")
        self.assertIsNone(self.s.pump())
    def test_close_expires(self):
        self.s.text("اقفل دي","audio")
        self.now+=16
        self.assertEqual(self.s.choose_close(True).kind,"rejected")
    def test_ask_app(self):
        self.assertEqual(self.s.text("افتح","audio").message,"choose-app")
        self.assertEqual(self.s.text("المفكرة","audio").kind,"staged")
        self.s.pump()
        self.assertEqual(self.backend.calls[0][0],DesktopAction("open","notepad"))
    def test_hybrid_no_target(self):
        self.assertEqual(self.s.text("كبر","audio",True).kind,"rejected")
    def test_hybrid_one_shot(self):
        intent=GestureIntent(GestureIntentKind.MOVE_CURSOR,self.now,x=.5,y=.5)
        self.s.gesture(intent,"scroll",True)
        self.assertEqual(self.s.pump().kind,"target_selected")
        self.assertEqual(self.s.text("كبر","audio",True).kind,"staged")
        self.s.pump()
        self.assertEqual(self.s.text("كبر","audio",True).kind,"rejected")
    def test_hybrid_expiry(self):
        self.s.gesture(GestureIntent(GestureIntentKind.MOVE_CURSOR,self.now,x=.5,y=.5),"scroll",True)
        self.s.pump()
        self.now+=5
        self.assertEqual(self.s.text("كبر","audio",True).kind,"rejected")
    def test_stale_gesture_and_stop(self):
        self.assertEqual(self.s.gesture(GestureIntent(GestureIntentKind.LEFT_CLICK,self.now-1),"scroll").kind,"rejected")
        self.s.text("انزل","typed")
        self.s.stop()
        self.assertIsNone(self.s.pump())
        self.assertFalse(self.s.enable(True))
        self.assertFalse(self.backend.calls)
    def test_palette_open_by_gesture(self):
        self.s.gesture(GestureIntent(GestureIntentKind.PALETTE,self.now),"scroll")
        self.assertTrue(self.s.palette)
        self.s.gesture(GestureIntent(GestureIntentKind.SCROLL,self.now,direction=ScrollDirection.DOWN),"scroll")
        self.s.gesture(GestureIntent(GestureIntentKind.LEFT_CLICK,self.now),"scroll")
        self.s.pump()
        self.assertEqual(self.backend.calls[0][0],DesktopAction("open","calculator"))
    def test_no_accidental_gesture_close_confirmation(self):
        self.s.text("اقفل دي","audio")
        self.s.gesture(GestureIntent(GestureIntentKind.LEFT_CLICK,self.now),"scroll")
        self.assertIsNone(self.s.pump())
        self.s.gesture(GestureIntent(GestureIntentKind.SCROLL,self.now,direction=ScrollDirection.DOWN),"scroll")
        self.assertIsNone(self.s.pump())
    def test_no_supported_window(self):
        self.backend.current=None
        self.assertEqual(self.s.text("اضغط","audio").kind,"rejected")
    def test_pointer_calibration(self):
        self.s.gesture(GestureIntent(GestureIntentKind.MOVE_CURSOR,self.now,x=.1,y=.9),"scroll")
        self.s.pump()
        self.assertEqual(self.backend.calls[0][0],DesktopAction("move",(1.,1.)))
    def test_voice_grid(self):
        self.s.text("مربع 5","audio")
        self.s.pump()
        self.assertEqual(self.backend.calls[0][0],DesktopAction("grid",5))

class TestSignal(unittest.TestCase):
    def test_rms(self):
        self.assertAlmostEqual(pcm_rms(struct.pack("<hh",16384,-16384)),.5)
    def test_voice_end_after_silence(self):
        gate=VoiceGate()
        loud=struct.pack("<h",5000)*1000
        silent=b"\0\0"*1000
        self.assertFalse(gate.feed(loud,1000)[1])
        self.assertTrue(gate.feed(silent,1000)[1])
    def test_no_speech_hard_cap(self):
        gate=VoiceGate()
        for _ in range(6): self.assertFalse(gate.feed(b"\0\0"*1000,1000)[1])
        self.assertTrue(gate.feed(b"\0\0"*1000,1000)[1])
        self.assertFalse(gate.speech)
    def test_auto_profile(self):
        g=1024**3
        self.assertEqual(ResourceMonitor().auto(32*g,10*g),"Performance")
        self.assertEqual(ResourceMonitor().auto(8*g,4*g),"Balanced")
        self.assertEqual(ResourceMonitor().auto(8*g,1*g),"Eco")
