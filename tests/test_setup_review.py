import unittest
from types import SimpleNamespace
from itertools import chain, repeat
from unittest.mock import MagicMock
from multimodal_assistant.media_worker import change_playback

class MediaFinalGuardTests(unittest.TestCase):
    def button(self):
        b=MagicMock(); b.element_info=SimpleNamespace(name='Play',process_id=7)
        b.is_visible.return_value=True; b.is_enabled.return_value=True
        return b
    def test_control_becomes_disabled_after_second_snapshot(self):
        b=self.button(); b.is_enabled.side_effect=chain([True,True],repeat(False))
        self.assertEqual(change_playback('playing',7,lambda:[b],lambda:True,sleep=lambda _:None),'target-changed')
        b.invoke.assert_not_called()
    def test_control_becomes_hidden_after_second_snapshot(self):
        b=self.button(); b.is_visible.side_effect=chain([True,True],repeat(False))
        self.assertEqual(change_playback('playing',7,lambda:[b],lambda:True,sleep=lambda _:None),'target-changed')
        b.invoke.assert_not_called()
