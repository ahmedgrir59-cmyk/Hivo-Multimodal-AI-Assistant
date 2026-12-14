"""New behavior and negative cases; portable, no real devices or model weights."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock
from multimodal_assistant.natural_intent import canonical_phrase
from multimodal_assistant.voice_memory import VoiceMemory
from multimodal_assistant.contracts import CommandStatus

class NaturalAndLearningTests(unittest.TestCase):
    def setUp(self):
        from test_application_controller import ApplicationControllerTests
        self.case=ApplicationControllerTests();self.case.setUp();self.app=self.case.app
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'memory.db';self.app.memory=VoiceMemory(self.path)
    def say(self,text,source='typed'):
        return self.app.submit_text(text,source=source)
    def test_natural_grammar_and_live_execution(self):
        cases={'لو سمحت حرك الصفحة لتحت':'انزل تحت','اعملي زوم ان':'كبر','روح للسلايد اللي بعده':'الصفحة التالية','ممكن افتحلي برنامج كروم':'افتح كروم','عايزك حرك الشاشة لفوق شوية':'اطلع فوق'}
        for phrase,expected in cases.items():
            with self.subTest(phrase=phrase):self.assertEqual(canonical_phrase(phrase),expected)
        self.assertEqual(self.say('لو سمحت حرك الصفحة لتحت','audio').kind,'staged')
        self.case.now+=.3;self.assertEqual(self.app.tick()[0].status,CommandStatus.SUCCEEDED)
        self.assertEqual(self.case.surface.read_position(self.case.target),52)
    def test_no_negative_question_compound_or_wav_expansion(self):
        for phrase in ('ما تحركش الصفحة لتحت','مش عايزك حرك الصفحة لتحت','لو سمحت حرك الصفحة لتحت؟','حرك الصفحة لتحت وبعدين اقفل','قال حرك الصفحة لتحت','حرك الصفحة لتحت او لفوق','افتحلي برنامج مش كروم','افتحلي cmd.exe'):
            with self.subTest(phrase=phrase):
                self.assertIsNone(canonical_phrase(phrase));self.assertEqual(self.say(phrase).kind,'rejected')
        self.assertEqual(self.say('لو سمحت حرك الصفحة لتحت','wav').kind,'rejected')
        self.assertEqual(self.app.tick(),[])
    def test_correction_of_unknown_then_confirm_no_execution(self):
        self.assertEqual(self.say('زحزح الورقة').kind,'rejected')
        self.assertEqual(self.say('قصدي انزل تحت').kind,'memory_proposed')
        self.assertFalse(self.path.exists());self.assertIsNone(self.app.pending_action)
        self.assertEqual(self.say('احفظ التعبير').kind,'memory_saved')
        self.assertEqual(VoiceMemory(self.path).resolve('زحزح الورقة'),'انزل تحت')
        self.assertEqual(self.say('زحزح الورقة').kind,'staged')
    def test_correction_expiry_and_wav_and_mode_switch(self):
        for mode in ('expiry','wav','switch','unrelated'):
            self.say('زحزح الورقة')
            if mode=='expiry':self.case.now+=16
            elif mode=='switch':self.app.set_hybrid_targeting(True);self.app.set_hybrid_targeting(False)
            elif mode=='unrelated':self.say('الغاء')
            self.assertNotEqual(self.say('قصدي انزل تحت','wav' if mode=='wav' else 'audio').kind,'memory_proposed')
            self.assertFalse(self.path.exists())
    def test_correction_context_cannot_bind_to_new_unknown_phrase(self):
        self.say('زحزح الورقة');old=self.app.audio_context()
        self.say('حرك الورق');fresh=self.app.audio_context()
        self.assertEqual(self.app.dispatch_captured_audio('قصدي انزل تحت',timestamp=self.case.now,context=old).kind,'rejected')
        self.assertEqual(self.app.dispatch_captured_audio('قصدي انزل تحت',timestamp=self.case.now,context=fresh).kind,'memory_proposed')
        self.assertEqual(self.app.memory_proposal.phrase,'حرك الورق')
    def test_ambiguous_scroll_asks_and_only_explicit_fresh_direction_executes(self):
        self.assertEqual(self.say('اعمل سكرول').kind,'direction_required')
        self.assertIsNone(self.app.pending_action);self.assertEqual(self.app.tick(),[])
        self.assertEqual(self.say('لتحت','audio').kind,'staged')
        self.case.now+=.3;self.assertEqual(self.app.tick()[0].status,CommandStatus.SUCCEEDED)
        self.assertEqual(self.case.surface.read_position(self.case.target),52)
        self.assertEqual(self.say('اعمل سكرول').kind,'direction_required')
        self.case.now+=16;self.assertEqual(self.say('لفوق').kind,'rejected')
    def test_ambiguous_and_builtin_commands_cannot_be_learned_over(self):
        for phrase in ('اعمل سكرول','حرك الصفحة لتحت','قصدي انزل تحت'):
            with self.subTest(phrase=phrase), self.assertRaises(ValueError):self.app.memory.save(phrase,'اطلع فوق',confirmed=True)



class DialogueTimingTests(unittest.TestCase):
    setUp=NaturalAndLearningTests.setUp
    say=NaturalAndLearningTests.say
    def test_dialog_clock_waits_for_actual_speech_and_old_token_cannot_revive(self):
        self.say('زحزح الورقة');self.say('قصدي انزل تحت')
        token=self.app.hold_dialog_for_speech('memory_confirm',45.)
        self.case.now+=20
        self.assertIsNotNone(self.app.memory_proposal)
        self.app.finish_dialog_speech(token)
        self.case.now+=14
        self.assertEqual(self.say('احفظ التعبير').kind,'memory_saved')
        self.app.finish_dialog_speech(token);self.assertIsNone(self.app.memory_proposal)
    def test_scroll_direction_cannot_retarget_new_foreground(self):
        from test_desktop_control import Fake
        from multimodal_assistant.desktop_control import DesktopSession
        from multimodal_assistant.win_desktop import Window
        backend=Fake();self.app.desktop=DesktopSession(backend,lambda:self.case.now)
        self.app.set_desktop_enabled(True)
        self.assertEqual(self.say('اعمل سكرول').kind,'direction_required')
        backend.current=Window(3,4,'edge')
        self.assertEqual(self.say('لتحت').kind,'rejected');self.assertIsNone(self.app.desktop.pump())
        self.assertFalse(backend.calls)
    def test_scroll_target_changes_between_readbacks_no_stage(self):
        from test_desktop_control import Fake
        from multimodal_assistant.desktop_control import DesktopSession
        from multimodal_assistant.win_desktop import Window
        backend=Fake();self.app.desktop=DesktopSession(backend,lambda:self.case.now)
        self.app.set_desktop_enabled(True)
        self.say('اعمل سكرول');old=backend.current;new=Window(5,6,'edge')
        backend.active=MagicMock(side_effect=[old,old,new])
        self.assertEqual(self.say('لتحت').kind,'rejected')
        self.assertIsNone(self.app.desktop.pump());self.assertFalse(backend.calls)
    def test_corrupted_database_cannot_execute_stale_cached_alias(self):
        self.app.memory.save('زحزح الورقة','انزل تحت',confirmed=True)
        self.assertEqual(self.app.memory.resolve('زحزح الورقة'),'انزل تحت')
        self.path.write_bytes(b'broken sqlite database')
        self.assertEqual(self.say('زحزح الورقة').kind,'rejected')
        self.assertEqual(self.path.read_bytes(),b'broken sqlite database')

class WhisperTests(unittest.TestCase):
    def test_offline_wrapper_whole_pcm_and_normalization(self):
        import json
        from multimodal_assistant.whisper_backend import WhisperPCMRecognizer
        model=MagicMock();stream=model.create_stream.return_value;stream.result.text='يا هيفو'
        recognizer=WhisperPCMRecognizer(model,16000)
        data=b'\x00\x80\xff\x7f'*800
        self.assertFalse(recognizer.AcceptWaveform(data));self.assertFalse(recognizer.AcceptWaveform(data))
        self.assertEqual(json.loads(recognizer.FinalResult())['text'],'يا هيفو')
        rate,pcm=stream.accept_waveform.call_args.args
        self.assertEqual(rate,16000);self.assertEqual(len(pcm),3200)
        self.assertEqual(pcm[:2],[-1.0,32767/32768])
        model.decode_stream.assert_called_once_with(stream)
        self.assertEqual(len(recognizer._data),0)
        with self.assertRaises(RuntimeError):recognizer.FinalResult()
    def test_empty_short_and_invalid_inputs_never_decode(self):
        import json
        from multimodal_assistant.whisper_backend import WhisperPCMRecognizer
        model=MagicMock();r=WhisperPCMRecognizer(model,16000)
        r.AcceptWaveform(b'\0\0');self.assertEqual(json.loads(r.FinalResult())['text'],'')
        r=WhisperPCMRecognizer(model,16000)
        with self.assertRaises(ValueError):r.AcceptWaveform(b'\0')
        with self.assertRaises(ValueError):r.AcceptWaveform(b'\0\0'*128001)
        model.decode_stream.assert_not_called()
    def test_rejected_common_decoder_never_calls_native_finalizer(self):
        from multimodal_assistant.audio_input import VoskUtteranceDecoder
        native=MagicMock();native.AcceptWaveform.return_value=False;dispatcher=MagicMock()
        d=VoskUtteranceDecoder(native,dispatcher,sample_rate_hz=16000)
        d.feed(b'\0\0',sample_rate_hz=16000,captured_at=2.)
        d.feed(b'\0\0',sample_rate_hz=16000,captured_at=1.)
        self.assertEqual(d.finish().rejection_reason,'out-of-order-audio');native.FinalResult.assert_not_called();dispatcher.dispatch.assert_not_called()
    def test_model_missing_fail_before_import_and_model_loaded_once(self):
        from multimodal_assistant import whisper_backend as w
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td,patch.object(w,'_loaded',None),patch.object(w.importlib,'import_module') as imp:
            root=Path(td)
            with self.assertRaises(FileNotFoundError):w.load_factory(root)
            imp.assert_not_called()
            for name in w.ASSETS:(root/name).write_bytes(b'asset')
            a=w.load_factory(root);b=w.load_factory(root)
            self.assertIs(a(16000).model,b(22050).model);imp.assert_called_once_with('sherpa_onnx')
    def test_whisper_transcript_question_is_not_stripped_into_command(self):
        import json
        from multimodal_assistant.whisper_backend import WhisperPCMRecognizer
        model=MagicMock();model.create_stream.return_value.result.text='انزل تحت؟'
        r=WhisperPCMRecognizer(model,16000);r.AcceptWaveform(b'\0\0'*1600)
        text=json.loads(r.FinalResult())['text'];self.assertEqual(text,'انزل تحت؟');self.assertIsNone(canonical_phrase(text))

class NeuralVoiceTests(unittest.TestCase):
    def test_supported_text_and_fixed_prompts(self):
        from multimodal_assistant.neural_voice import valid_arabic_text,memory_confirmation_text
        from multimodal_assistant.spoken_feedback import PROMPTS
        import importlib.util
        path=Path(__file__).resolve().parents[1]/'scripts'/'build_kemetone_cache.py'
        spec=importlib.util.spec_from_file_location('kemetone_generator',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        self.assertEqual(set(m.DIACRITIZED),set(PROMPTS))
        for text in m.DIACRITIZED.values():self.assertTrue(valid_arabic_text(text),text)
        self.assertTrue(valid_arabic_text(memory_confirmation_text('انزل تحت')))
        self.assertIsNone(memory_confirmation_text('اقفل'))
        for bad in ('','abc','قول 123','كلمة\nتانية','\u202eحاجة','.'*10,'س'*181):self.assertFalse(valid_arabic_text(bad))
    def test_generated_pcm_bounded_and_silence_rejected(self):
        import numpy as np
        from multimodal_assistant.neural_voice import KemetoneEngine
        engine=object.__new__(KemetoneEngine);engine.g2p=lambda text:'abc';engine.voice=[0]*10;engine.torch=MagicMock();engine.np=np;engine.model=MagicMock()
        output=engine.model.return_value.detach.return_value.cpu.return_value.numpy
        output.return_value=np.full(2400,.25,dtype=np.float32)
        self.assertEqual(len(engine.synthesize('تمام')),4800)
        output.return_value=np.full(240001,.25,dtype=np.float32)
        self.assertEqual(len(engine.synthesize('تمام')),480002)
        for values in (np.zeros(2400),np.array([float('nan')]),np.ones(480001)):
            output.return_value=values
            with self.assertRaises(ValueError):engine.synthesize('تمام')
    def test_dynamic_text_is_stdin_only_no_shell_and_stop_no_fallback(self):
        from multimodal_assistant.spoken_feedback import LocalSpeech
        import os,sys
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{'HIVO_KEMETONE_PYTHON':sys.executable,'HIVO_KEMETONE_MODEL_DIR':td}):
            v=LocalSpeech();proc=MagicMock();proc.poll.return_value=None
            with patch('multimodal_assistant.spoken_feedback.subprocess.Popen',return_value=proc) as spawn:
                self.assertTrue(v._start_neural(text='تمام يا فندم',fallback_key='wake'))
                args=spawn.call_args.args[0];self.assertIn('--text-stdin',args);self.assertNotIn('تمام يا فندم',args)
                proc.stdin.write.assert_called_once_with('تمام يا فندم'.encode())
                v.stop();proc.poll.return_value=1;self.assertEqual(v.poll(),1);self.assertEqual(spawn.call_count,1)

class ApprovedAppTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.install=self.root/'Programs';self.install.mkdir();self.exe=self.install/'design.exe';self.exe.write_bytes(b'MZtest app')
        from multimodal_assistant.approved_apps import ApprovedApps
        self.db=ApprovedApps(self.root/'approved.db',[self.install])
    def test_explicit_approval_persists_and_revokes(self):
        from multimodal_assistant.approved_apps import ApprovedApps
        with self.assertRaises(ValueError):self.db.approve('design',self.exe)
        self.assertFalse(self.db.path.exists());self.assertIsNone(self.db.executable('design'))
        self.db.approve('برنامج التصميم',self.exe,confirmed=True)
        other=ApprovedApps(self.db.path,[self.install]);self.assertEqual(other.executable('برنامج التصميم'),self.exe)
        other.revoke('برنامج التصميم');self.assertIsNone(self.db.executable('برنامج التصميم'))
    def test_modified_or_replaced_executable_requires_new_approval(self):
        self.db.approve('design',self.exe,confirmed=True);self.exe.write_bytes(b'MZchanged app')
        self.assertIsNone(self.db.executable('design'))
        self.db.approve('design',self.exe,confirmed=True);self.assertEqual(self.db.executable('design'),self.exe)
    def test_denied_executables_outside_roots_and_links(self):
        outside=self.root/'outside.exe';outside.write_bytes(b'MZtest')
        shell=self.install/'cmd.exe';shell.write_bytes(b'MZtest')
        link=self.install/'link.exe';link.symlink_to(self.exe)
        for p in (outside,shell,link):
            with self.subTest(p=p),self.assertRaises(ValueError):self.db.approve('design',p,confirmed=True)
    def test_native_launch_is_exact_executable_no_arguments_and_never_reports_verified(self):
        from multimodal_assistant.win_desktop import NativeDesktop
        from multimodal_assistant.desktop_control import DesktopAction
        from unittest.mock import patch
        backend=object.__new__(NativeDesktop);backend.available=True;backend.approved_apps=self.db;backend.emergency_pressed=lambda:False
        with patch('multimodal_assistant.win_desktop.subprocess.Popen') as spawn:
            self.assertEqual(backend.execute(DesktopAction('open_registered','design'),None).kind,'rejected');spawn.assert_not_called()
            self.db.approve('design',self.exe,confirmed=True)
            self.assertEqual(backend.execute(DesktopAction('open_registered',self.db.request('design')),None).kind,'sent')
            spawn.assert_called_once_with([str(self.exe)],shell=False,cwd=str(self.exe.parent))
    def test_dynamic_commands_require_opt_in_and_live_or_typed_source(self):
        from test_desktop_control import Fake
        from multimodal_assistant.desktop_control import DesktopSession,DesktopAction
        backend=Fake();backend.approved_apps=self.db;s=DesktopSession(backend,lambda:100.)
        self.db.approve('design',self.exe,confirmed=True)
        self.assertEqual(s.text('افتح design','typed').kind,'rejected')
        s.enable(True)
        for phrase,source in [('افتح design','wav'),('افتح design & cmd','typed'),('افتح unapproved','typed'),('مش افتح design','audio')]:
            self.assertEqual(s.text(phrase,source).kind,'rejected');self.assertIsNone(s.pump())
        self.assertEqual(s.text('افتح design','audio').kind,'staged');self.assertFalse(backend.calls)
        self.assertEqual(s.pump().kind,'sent');self.assertEqual(backend.calls[0][0],DesktopAction('open_registered',self.db.request('design')))
        self.assertEqual(s.text('افتح','typed').kind,'clarification_required')
        self.assertEqual(s.text('design','typed').kind,'staged');s.pump()
    def test_staged_approval_cannot_be_rebound_to_new_executable(self):
        from multimodal_assistant.win_desktop import NativeDesktop
        from multimodal_assistant.desktop_control import DesktopAction
        from unittest.mock import patch
        backend=object.__new__(NativeDesktop);backend.available=True;backend.approved_apps=self.db;backend.emergency_pressed=lambda:False
        self.db.approve('design',self.exe,confirmed=True);old=self.db.request('design')
        replacement=self.install/'replacement.exe';replacement.write_bytes(b'MZreplacement')
        self.db.approve('design',replacement,confirmed=True)
        with patch('multimodal_assistant.win_desktop.subprocess.Popen') as spawn:
            self.assertEqual(backend.execute(DesktopAction('open_registered',old),None).kind,'rejected');spawn.assert_not_called()
    def test_friendly_arabic_label_preserved_in_launch_request(self):
        from multimodal_assistant.natural_intent import requested_app_name
        self.db.approve('برنامج التصميم',self.exe,confirmed=True)
        self.assertEqual(self.db.request(requested_app_name('افتح برنامج التصميم')).name,'برنامج التصميم')
        self.assertEqual(self.db.request(requested_app_name('افتح التصميم')).name,'برنامج التصميم')
    def test_readonly_inventory_does_not_follow_linked_root(self):
        from multimodal_assistant.device_index import discover_shortcuts
        (self.install/'Example.lnk').write_text('not executed')
        rootlink=self.root/'linked';rootlink.symlink_to(self.install,target_is_directory=True)
        self.assertEqual(discover_shortcuts([rootlink]),())
        self.assertEqual(discover_shortcuts([self.install]),('Example',))

if __name__=='__main__':unittest.main()
