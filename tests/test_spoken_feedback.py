import unittest
from unittest.mock import patch, MagicMock
from multimodal_assistant.spoken_feedback import LocalSpeech, PROMPTS

class SpeechTests(unittest.TestCase):
    def test_fixed_prompt_only_and_stop(self):
        voice = LocalSpeech()
        proc = MagicMock()
        proc.poll.return_value = None
        with patch("multimodal_assistant.spoken_feedback.os.name", "nt"), patch(
            "multimodal_assistant.spoken_feedback.subprocess.Popen", return_value=proc
        ) as spawn:
            self.assertFalse(voice.speak("arbitrary"))
            self.assertTrue(voice.speak("clarify"))
            self.assertTrue(voice.busy)
            proc.stdin.write.assert_called_once_with(PROMPTS["clarify"].encode("utf-8"))
            self.assertFalse(voice.speak("done"))
            self.assertEqual(spawn.call_count, 1)
            voice.stop()
            proc.terminate.assert_called_once()
            self.assertTrue(voice.busy)
            proc.poll.return_value = 0
            self.assertEqual(voice.poll(), 0)
            self.assertFalse(voice.busy)
