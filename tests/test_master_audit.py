"""Independent regressions for cross-component faults; no physical devices."""
import importlib.util
from pathlib import Path
import queue
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from multimodal_assistant.desktop_app import _AudioWorker, AssistantDesktopApp
from multimodal_assistant.voice_memory import VoiceMemory
from multimodal_assistant.voice_session import VoiceSession
from multimodal_assistant.router import CommandRouter
from multimodal_assistant.contracts import Command, TargetLease, CommandStatus
from multimodal_assistant.runtime_metrics import VoiceGate
from multimodal_assistant.audio_input import SoundDeviceAudioSource

class AuditTests(unittest.TestCase):
    def test_duplicate_router_identity_cannot_execute_twice(self):
        t=TargetLease('test',1,1); port=MagicMock()
        port.set_test_window_caption.return_value=True
        router=CommandRouter(t,port,dry_run=False,clock=lambda:10.)
        c=Command('same','set_test_window_caption','test',10.,caption='marker')
        self.assertEqual(router.submit(c).status,CommandStatus.QUEUED)
        self.assertEqual(router.submit(c).status,CommandStatus.REJECTED)
        self.assertEqual(router.process_pending()[0].status,CommandStatus.SUCCEEDED)
        self.assertEqual(router.submit(c).status,CommandStatus.REJECTED)
        self.assertEqual(router.process_pending(),[])
        port.set_test_window_caption.assert_called_once()

    def test_future_command_cannot_wait_until_it_becomes_valid(self):
        t=TargetLease('test',1,1); port=MagicMock(); clock=[10.]
        router=CommandRouter(t,port,dry_run=False,clock=lambda:clock[0])
        c=Command('future','set_test_window_caption','test',11.,caption='marker')
        self.assertEqual(router.submit(c).status,CommandStatus.REJECTED)
        clock[0]=11.
        self.assertEqual(router.process_pending(),[])
        port.set_test_window_caption.assert_not_called()

    def test_audio_diagnostics_are_owned_by_capture(self):
        a=_AudioWorker(lambda:None,MagicMock(),queue.Queue())
        b=_AudioWorker(lambda:None,MagicMock(),queue.Queue())
        a._put('audio:routed:rejected'); event=a._events.get_nowait()
        app=object.__new__(AssistantDesktopApp); app._audio=b
        self.assertFalse(app._accept_audio_event(event))
        app._audio=a; self.assertTrue(app._accept_audio_event(event))
        a.feedback_retired=True
        self.assertFalse(app._accept_audio_event(event))
        a._put('audio:cleanup-failed')
        self.assertTrue(app._accept_audio_event(a._events.get_nowait()))

    def test_raw_transcript_diagnostic_opt_in(self):
        app=object.__new__(AssistantDesktopApp)
        app._audio_diagnostic_var=MagicMock(); app._transcript_debug=MagicMock()
        app._transcript_debug.get.return_value=False
        app._record_audio_diagnostic('audio:heard:private example')
        self.assertNotIn('private example',str(app._audio_diagnostic_var.set.call_args))
        app._transcript_debug.get.return_value=True
        app._record_audio_diagnostic('audio:heard:private example')
        self.assertIn('private example',str(app._audio_diagnostic_var.set.call_args))

    def test_memory_modal_blocks_handsfree_and_all_audio_entry_points(self):
        app=object.__new__(AssistantDesktopApp); app._memory_editing=True
        app._handsfree_var=MagicMock(); app._handsfree_var.get.return_value=True
        app._voice_session=VoiceSession(); app.controller=MagicMock(stopped=False)
        app._audio=None; app._speech_enabled=MagicMock(); app._toggle_speech=MagicMock()
        app._voice_session_label=MagicMock(); app._clear_voice_context=MagicMock()
        app.status=MagicMock(); app._speech_blocks_audio=MagicMock(return_value=False)
        app._toggle_handsfree()
        self.assertEqual(app._voice_session.state,'off')
        with patch('multimodal_assistant.desktop_app._AudioWorker') as worker:
            self.assertFalse(app._start_audio(lambda:None))
            worker.assert_not_called()

    def test_vad_does_not_raise_noise_floor_using_detected_speech(self):
        # A calibrated threshold is 0.012. A soft 0.0122 signal must not be
        # folded into the baseline before the onset decision.
        gate=VoiceGate(); gate.noise=.004
        gate.feed((400).to_bytes(2,'little',signed=True)*1600,16000)
        self.assertTrue(gate.speech)

    def test_voice_memory_removes_deleted_text_from_database_pages(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'memory.db'; memory=VoiceMemory(path)
            phrase='uniquepersonalphrase'
            memory.save(phrase,'انزل تحت',confirmed=True)
            self.assertIn(phrase.encode(),path.read_bytes())
            memory.delete(phrase)
            self.assertNotIn(phrase.encode(),path.read_bytes())

    def test_mic_late_callback_cannot_repopulate_closed_queue(self):
        module=MagicMock(); source=SoundDeviceAudioSource(sample_rate_hz=16000,chunk_frames=2,sounddevice_module=module)
        source.start(); cb=module.InputStream.call_args.kwargs['callback']; source.close()
        cb(b'\x01\x00'*2,2,None,False)
        self.assertTrue(source._queue.empty())
        source.start()
        cb(b'\x01\x00'*2,2,None,False)
        self.assertTrue(source._queue.empty())
        new_cb=module.InputStream.call_args.kwargs['callback']
        new_cb(b'\x01\x00'*2,2,None,False)
        self.assertFalse(source._queue.empty()); source.close()

    def test_benchmark_uses_production_rejection_for_multiple_segments(self):
        path=Path(__file__).resolve().parents[1]/'scripts'/'compare_live_asr.py'
        spec=importlib.util.spec_from_file_location('bench',path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        recognizer=MagicMock(); recognizer.AcceptWaveform.return_value=True
        recognizer.Result.side_effect=['{"text":"يا هيفو"}','{"text":"انزل تحت"}']
        recognizer.FinalResult.return_value='{"text":""}'
        result=mod.decode_vosk_trial(recognizer,b'\x00\x00'*3200)
        self.assertEqual(result['rejection_reason'],'multiple-completed-segments')
        self.assertEqual(result['text'],'')


class LearningTests(unittest.TestCase):
    def setUp(self):
        from test_application_controller import ApplicationControllerTests
        self.case=ApplicationControllerTests(); self.case.setUp()
        self.app=self.case.app
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/'aliases.db'; self.app.memory=VoiceMemory(self.path)

    def say(self,text,source='typed'):
        return self.app.submit_text(text,source=source)

    def test_explicit_teaching_requires_second_turn_and_executes_nothing(self):
        self.assertEqual(self.say('احفظ نزل الصفحة بمعنى انزل تحت').kind,'memory_proposed')
        self.assertFalse(self.path.exists()); self.assertIsNone(self.app.pending_action)
        self.assertEqual(self.say('احفظ التعبير').kind,'memory_saved')
        self.assertIsNone(self.app.pending_action)
        self.assertEqual(VoiceMemory(self.path).resolve('نزل الصفحة'),'انزل تحت')
        self.assertEqual(self.say('نزل الصفحة').kind,'staged')
        self.case.now+=.3
        self.assertEqual(self.app.tick()[0].status,CommandStatus.SUCCEEDED)

    def test_cancel_expire_and_mode_change_never_save(self):
        for mode in ('cancel','expire','mode'):
            self.assertEqual(self.say('احفظ نزل الصفحة بمعنى انزل تحت').kind,'memory_proposed')
            if mode=='cancel': self.assertEqual(self.say('إلغاء').kind,'memory_cancelled')
            elif mode=='expire': self.case.now+=16
            else: self.app.set_hybrid_targeting(True); self.app.set_hybrid_targeting(False)
            self.assertNotEqual(self.say('احفظ التعبير').kind,'memory_saved')
            self.assertFalse(self.path.exists())

    def test_wav_cannot_teach_or_confirm_and_close_is_not_a_target(self):
        self.assertEqual(self.say('احفظ نزل الصفحة بمعنى انزل تحت','wav').kind,'rejected')
        self.assertEqual(self.say('احفظ اقفل النافذة بمعنى انزل تحت').kind,'rejected')
        self.assertEqual(self.say('احفظ نزل الصفحة بمعنى اقفل').kind,'rejected')
        self.assertEqual(self.say('احفظ نزل الصفحة بمعنى انزل تحت').kind,'memory_proposed')
        self.assertEqual(self.say('احفظ التعبير','wav').kind,'rejected')
        self.assertFalse(self.path.exists()); self.assertIsNotNone(self.app.memory_proposal)

    def test_stale_voice_confirmation_cannot_apply_to_new_proposal(self):
        self.assertEqual(self.say('احفظ نزل الصفحة بمعنى انزل تحت').kind,'memory_proposed')
        old=self.app.audio_context()
        self.say('إلغاء'); self.say('احفظ نزل الصفحة بمعنى اطلع فوق')
        result=self.app.dispatch_captured_audio('احفظ التعبير',timestamp=self.case.now,context=old)
        self.assertEqual(result.kind,'rejected'); self.assertFalse(self.path.exists())
        fresh=self.app.audio_context()
        self.assertEqual(self.app.dispatch_captured_audio('احفظ التعبير',timestamp=self.case.now,context=fresh).kind,'memory_saved')
        self.assertEqual(VoiceMemory(self.path).resolve('نزل الصفحة'),'اطلع فوق')

    def test_stop_overrides_memory_dialog_and_no_alias_is_saved(self):
        self.say('احفظ نزل الصفحة بمعنى انزل تحت')
        self.assertEqual(self.say('وقف').kind,'stopped')
        self.assertIsNone(self.app.memory_proposal)
        self.assertFalse(self.path.exists())

class CaptureBoundaryTests(unittest.TestCase):
    def test_truncated_wav_is_not_an_end_of_stream(self):
        import wave
        from multimodal_assistant.audio_input import WavAudioSource, AudioReadKind
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.wav'
            with wave.open(str(p),'wb') as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b'\x01\x00'*100)
            p.write_bytes(p.read_bytes()[:-20])
            src=WavAudioSource(p); src.start()
            try:
                self.assertEqual(src.read(.1).kind,AudioReadKind.SOURCE_ERROR)
            finally: src.close()

    def test_out_of_order_pcm_cannot_dispatch(self):
        from multimodal_assistant.audio_input import VoskUtteranceDecoder
        r=MagicMock(); r.AcceptWaveform.return_value=False; r.FinalResult.return_value='{"text":"انزل تحت"}'
        dispatch=MagicMock(); d=VoskUtteranceDecoder(r,dispatch,sample_rate_hz=16000)
        d.feed(b'\0\0',sample_rate_hz=16000,captured_at=2.)
        d.feed(b'\0\0',sample_rate_hz=16000,captured_at=1.)
        self.assertEqual(d.finish().rejection_reason,'out-of-order-audio'); dispatch.dispatch.assert_not_called()

    def test_invalid_sample_rate_rejected_before_calibration(self):
        from multimodal_assistant.audio_input import AudioChunk, AudioReadKind, AudioReadResult
        source=MagicMock(); source.read.return_value=AudioReadResult(AudioReadKind.FRAME,AudioChunk(b'\0\0',0,time.monotonic()))
        source.close.return_value=True; source.capture_error=None
        dispatcher=MagicMock(); dispatcher.desktop=None
        worker=_AudioWorker(lambda:source,dispatcher,queue.Queue(),auto_end=True,calibrate=True)
        with patch('multimodal_assistant.desktop_app._load_local_vosk_model',return_value=(MagicMock(),object())):
            worker._run()
        self.assertIn('audio:rejected:unsupported-sample-rate',list(worker._events.queue))
        dispatcher.dispatch.assert_not_called()

    def test_manual_finish_cannot_route_a_truncated_positive_prefix(self):
        import json
        from multimodal_assistant.audio_input import AudioChunk, AudioReadKind, AudioReadResult
        source=MagicMock(); source.close.return_value=True; source.capture_error=None
        dispatcher=MagicMock(); dispatcher.desktop=None
        worker=_AudioWorker(lambda:source,dispatcher,queue.Queue(),auto_end=True)
        def read(_timeout):
            worker.finish_utterance()
            return AudioReadResult(AudioReadKind.FRAME,AudioChunk(b'\x00\x20'*1600,16000,time.monotonic()))
        source.read.side_effect=read
        recognizer=MagicMock(); recognizer.AcceptWaveform.return_value=False
        recognizer.FinalResult.return_value=json.dumps({'text':'انزل تحت'})
        vosk=MagicMock(); vosk.KaldiRecognizer.return_value=recognizer
        with patch('multimodal_assistant.desktop_app._load_local_vosk_model',return_value=(vosk,object())):
            worker._run()
        self.assertIn('audio:rejected:manual-finish-incomplete-utterance',list(worker._events.queue))
        dispatcher.dispatch.assert_not_called()

    def test_discontinuity_at_close_cannot_route_even_if_release_succeeds(self):
        from test_voice_session import Source, VoiceTests
        class ErrorAtClose(Source):
            capture_error=None
            def close(self):
                self.capture_error='input-status'
                return super().close()
        worker,dispatcher,_=VoiceTests().worker('active','انزل تحت',ErrorAtClose())
        self.assertEqual(worker.session_outcome,'audio:failed:input-status')
        self.assertFalse(worker.cleanup_failed)
        self.assertEqual(dispatcher.calls,[])

if __name__=='__main__': unittest.main()
