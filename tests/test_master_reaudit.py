import unittest, os, sys, threading, json
from unittest.mock import patch
from multimodal_assistant.local_chat import answer_text
from multimodal_assistant.resident_worker import ResidentWorker

class ReplyTests(unittest.TestCase):
    def test_screenshot_filler_loop(self):
        self.assertIsNone(answer_text('ممكن نتكلم بس بس في الموضوع.','أنا زهقان'))
        self.assertEqual(answer_text('لا لا، مش كده.','متأكد؟'),'لا لا، مش كده.')
    def test_non_arabic_reply_to_arabic(self):
        self.assertIsNone(answer_text('Hello my friend','إزيك؟'))
        self.assertEqual(answer_text('5','اتنين زائد تلاتة كام؟'),'5')
    def test_cancel_completed_frame_race(self):
        pool=ResidentWorker();self.addCleanup(pool.abort)
        # Acquire lock before child can finalize a valid response, then cancel.
        with pool._lock:
            req=pool.submit([sys.executable,'-I','-c','import sys;sys.stdin.readline();print("true",flush=True);sys.stdin.readline()'],os.environ.copy(),{},3)
            import time
            end=time.monotonic()+2
            while req.returncode is None and time.monotonic()<end:time.sleep(.005)
            self.assertEqual(req.returncode,0)
            req.kill()
        self.assertTrue(req.finished.wait(4));self.assertNotEqual(req.returncode,0);self.assertIsNone(req.value)

    def test_numeric_reply_is_speakable(self):
        from multimodal_assistant.neural_voice import speech_segments
        self.assertEqual(speech_segments('٥',conversational=True),('خمسة',))
        self.assertEqual(speech_segments('2 + 3 = 5',conversational=True),('اتنين زائد تلاتة يساوي خمسة',))
        with self.assertRaises(ValueError):speech_segments('abc')
    def test_missing_egyptian_voice_does_not_switch_dialect(self):
        from multimodal_assistant.spoken_feedback import LocalSpeech
        s=LocalSpeech(resident=True)
        with patch('multimodal_assistant.spoken_feedback.os.name','nt'),patch.object(LocalSpeech,'neural_configured',False),patch.object(s,'_speak_windows_text') as fallback:
            self.assertFalse(s.speak_personalized('أهلا',conversational=True));fallback.assert_not_called()
