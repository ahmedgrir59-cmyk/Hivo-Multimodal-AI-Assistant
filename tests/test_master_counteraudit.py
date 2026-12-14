"""Counterexamples for cross-component correctness; no native devices."""
import os
import unittest
from unittest.mock import MagicMock
from multimodal_assistant.contracts import Command, CommandStatus, TargetLease
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.desktop_control import DesktopSession
from test_desktop_control import Fake

class PostconditionTests(unittest.TestCase):
    def test_success_requires_observed_direction_and_bounded_magnitude(self):
        target=TargetLease('surface',os.getpid(),1)
        for action,method,read,payload,changes in (
            ('scroll_by','scroll_by','read_position',{'scroll_delta':2},[0,-2,3]),
            ('navigate_by','navigate_by','read_position',{'navigation_delta':1},[0,-10,11]),
            ('zoom_by','zoom_by','read_zoom',{'zoom_delta':10},[0,-10,20]),
        ):
            for change in changes:
                with self.subTest(action=action,change=change):
                    surface=MagicMock(); getattr(surface,method).return_value=True
                    getattr(surface,read).side_effect=[100,100+change]
                    r=CommandRouter(target,object(),scroll_surface=surface,dry_run=False,clock=lambda:10.)
                    r.submit(Command('id',action,'surface',10.,**payload))
                    self.assertEqual(r.process_pending()[0].status,CommandStatus.FAILED)
    def test_unreadable_precondition_prevents_effect(self):
        target=TargetLease('surface',os.getpid(),1)
        surface=MagicMock(); surface.read_position.return_value=None
        r=CommandRouter(target,object(),scroll_surface=surface,dry_run=False,clock=lambda:10.)
        r.submit(Command('id','scroll_by','surface',10.,scroll_delta=2))
        self.assertEqual(r.process_pending()[0].status,CommandStatus.FAILED)
        surface.scroll_by.assert_not_called()
    def test_partial_boundary_movement_is_valid(self):
        target=TargetLease('surface',os.getpid(),1)
        surface=MagicMock(); surface.scroll_by.return_value=True
        surface.read_position.side_effect=[99,100]
        r=CommandRouter(target,object(),scroll_surface=surface,dry_run=False,clock=lambda:10.)
        r.submit(Command('id','scroll_by','surface',10.,scroll_delta=2))
        self.assertEqual(r.process_pending()[0].status,CommandStatus.SUCCEEDED)

class RecordedConsentTests(unittest.TestCase):
    def setUp(self):
        self.backend=Fake(); self.s=DesktopSession(self.backend,lambda:100.)
        self.s.enable(True)
    def test_recorded_confirmation_cannot_close_a_real_window(self):
        self.assertEqual(self.s.text('اقفل دي','typed').kind,'clarification_required')
        self.assertNotEqual(self.s.text('ايوه','wav').kind,'staged')
        self.assertIsNone(self.s.pump()); self.assertFalse(self.backend.calls)
        self.assertEqual(self.s.text('ايوه','typed').kind,'staged')
        self.assertEqual(self.s.pump().kind,'sent')
    def test_direct_recorded_confirmation_cannot_bypass_text_gate(self):
        self.s.text('اقفل دي','typed')
        self.assertEqual(self.s.choose_close(True,source='wav').kind,'rejected')
        self.assertIsNone(self.s.pump())
    def test_recorded_audio_can_cancel_without_authorizing(self):
        self.s.text('اقفل دي','typed')
        self.assertEqual(self.s.text('لا','wav').kind,'cancelled')
        self.assertIsNone(self.s.pump())

class ConcurrentBoundaries(unittest.TestCase):
    def test_same_id_concurrent_submit_only_one_effect(self):
        from concurrent.futures import ThreadPoolExecutor
        from multimodal_assistant.scroll_surface import AppOwnedScrollSurface
        target=TargetLease('surface',os.getpid(),1)
        surface=AppOwnedScrollSurface(target)
        r=CommandRouter(target,object(),scroll_surface=surface,dry_run=False,clock=lambda:10.)
        command=Command('same','scroll_by','surface',10.,scroll_delta=2)
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes=list(pool.map(lambda _:r.submit(command).status,range(80)))
        self.assertEqual(outcomes.count(CommandStatus.QUEUED),1)
        self.assertEqual(r.process_pending()[0].status,CommandStatus.SUCCEEDED)
        self.assertEqual(surface.read_position(target),52)
        self.assertEqual(r.process_pending(),[])
    def test_database_limit_and_authoritative_reads_under_concurrent_writes(self):
        import tempfile
        from pathlib import Path
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch
        from multimodal_assistant.voice_memory import VoiceMemory
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'aliases.db'
            memory=VoiceMemory(path)
            memory.save('personal phrase','انزل تحت',confirmed=True)
            peers=[VoiceMemory(path) for _ in range(8)]
            phrases=['alias '+chr(97+i) for i in range(8)]
            def save(args):
                peer,phrase=args
                try: peer.save(phrase,'اطلع فوق',confirmed=True);return True
                except ValueError:return False
            with patch.object(VoiceMemory,'LIMIT',4), ThreadPoolExecutor(max_workers=8) as pool:
                outcomes=list(pool.map(save,zip(peers,phrases)))
                self.assertEqual(sum(outcomes),3)
                self.assertEqual(len(memory.entries()),4)
                peers[0].delete('personal phrase')
                self.assertEqual(memory.resolve('personal phrase'),'personal phrase')
