"""Local chat isolation, process lifetime, resource policy, app discovery/readback.
No real GGUF weights, Windows GUI, mic, or speaker are required by these tests.
"""
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

from multimodal_assistant.local_chat import ChatConfig, ChatJob, admission, bounded_messages, question, answer_text, GIB
from multimodal_assistant.desktop_app import AssistantDesktopApp, _AudioWorker
from multimodal_assistant.voice_session import VoiceSession
from multimodal_assistant.runtime_metrics import ResourceMonitor, effective_camera_profile, conversation_pressure
from multimodal_assistant.natural_intent import canonical_phrase
from multimodal_assistant.approved_apps import discover_install_executables
from multimodal_assistant.desktop_control import DesktopSession, DesktopResult
from multimodal_assistant.win_desktop import NativeDesktop, Window


class ChatRouting(unittest.TestCase):
    def setUp(self):
        from test_application_controller import ApplicationControllerTests
        self.case=ApplicationControllerTests();self.case.setUp()
        self.c=self.case.app;self.c.chat_enabled=True
        from multimodal_assistant.voice_memory import VoiceMemory
        td=tempfile.TemporaryDirectory();self.addCleanup(td.cleanup)
        self.c.memory=VoiceMemory(Path(td.name)/'memory.db')
    def say(self, text, source='typed'):
        return self.c.submit_text(text,source=source)
    def test_question_is_read_only(self):
        self.assertEqual(self.say('ازاي افتح كروم').kind,'chat_requested')
        self.assertEqual(self.c.chat_request[2],'ازاي افتح كروم')
        self.assertIsNone(self.c.pending_action);self.assertEqual(self.c.tick(),[])
    def test_normal_commands_still_route_without_model(self):
        self.assertEqual(self.say('انزل تحت').kind,'staged')
        self.assertIsNone(self.c.chat_request)
        self.case.now+=.3
        self.assertEqual(self.c.tick()[0].status.value,'succeeded')
    def test_wav_and_untrusted_source_cannot_send_question(self):
        for source in ('wav','gesture','network'):
            self.assertNotEqual(self.say('اسأل ايه الذكاء الاصطناعي',source).kind,'chat_requested')
            self.assertIsNone(self.c.chat_request)
    def test_new_valid_turn_invalidates_chat(self):
        self.say('اسأل ايه الذكاء الاصطناعي');first=self.c.chat_request
        self.say('اسأل اشرح الذاكرة');second=self.c.chat_request
        self.assertGreater(second[0],first[0]);self.assertNotEqual(first,second)
        self.say('انزل تحت');self.assertIsNone(self.c.chat_request)
    def test_emergency_stop_clears_request(self):
        self.say('ليه السما زرقا');self.say('وقف')
        self.assertTrue(self.c.stopped);self.assertIsNone(self.c.chat_request)
    def test_existing_clarification_is_not_intercepted(self):
        self.say('اعمل سكرول');candidate=self.c.correction_pending
        self.assertEqual(self.say('اسأل عن السما').message,'finish-existing-dialog-first')
        self.assertIs(self.c.correction_pending,candidate);self.assertIsNone(self.c.chat_request)
    def test_explicit_question_can_follow_unknown_without_learning_it(self):
        self.say('كلام غريب');self.assertIsNotNone(self.c.correction_pending)
        self.assertEqual(self.say('ايه الذكاء الاصطناعي').kind,'chat_requested')
        self.assertIsNone(self.c.correction_pending)
    def test_chat_disabled_keeps_original_policy(self):
        self.c.chat_enabled=False
        self.assertEqual(self.say('ايه الذكاء الاصطناعي').kind,'rejected')
        self.assertIsNone(self.c.chat_request)
    def test_audio_wake_plus_question_routes_once(self):
        worker=_AudioWorker(lambda:None,self.c,queue.Queue(),session_role='standby')
        result=worker.dispatch('يا هيفو اسأل ايه الذكاء',timestamp=self.case.now)
        self.assertEqual(result.kind,'session-wake-command')
        self.assertEqual(self.c.chat_request[2],'ايه الذكاء')
        self.assertIsNone(self.c.pending_action)
    def test_no_wake_no_question(self):
        worker=_AudioWorker(lambda:None,self.c,queue.Queue(),session_role='standby')
        self.assertEqual(worker.dispatch('ايه الذكاء',timestamp=self.case.now).kind,'session-ignore')
        self.assertIsNone(self.c.chat_request)
    def test_mode_change_makes_request_stale(self):
        self.say('ايه الذكاء');request=self.c.chat_request
        self.c.set_hybrid_targeting(True)
        self.assertNotEqual(request[1],self.c.audio_context()[0])


class ChatProcessTests(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory();self.addCleanup(td.cleanup)
        self.model=Path(td.name)/'model.gguf';self.model.write_bytes(b'GGUFfake')
        self.config=ChatConfig(Path(sys.executable).resolve(),self.model)
    def test_config_requires_local_header_and_explicit_paths(self):
        env={'HIVO_CHAT_PYTHON':str(self.config.interpreter),'HIVO_CHAT_MODEL':str(self.model)}
        with patch.dict(os.environ,env,clear=True):
            self.assertEqual(ChatConfig.from_env(),self.config)
            self.model.write_bytes(b'NOPEfake')
            self.assertIsNone(ChatConfig.from_env())
        with patch.dict(os.environ,{},clear=True):self.assertIsNone(ChatConfig.from_env())
    def test_invalid_inputs_and_bounded_history(self):
        self.assertIsNone(question('انزل تحت'));self.assertIsNone(question('هل '+('x'*400)))
        self.assertIsNone(question('ايه \x00'))
        self.assertEqual(question('وضح أكتر'),'وضح أكتر')
        history=[('q'+str(i),'a'+str(i)) for i in range(10)]
        messages=bounded_messages(history,'question')
        self.assertEqual([m['content'] for m in messages[1:]],['q8','a8','q9','a9','question'])
        self.assertIsNone(answer_text('<think>hidden</think>'))
        self.assertIsNone(answer_text('x'*321))
    def test_admission_fails_closed_and_no_gpu_claim(self):
        self.assertFalse(admission(GIB,None));self.assertFalse(admission(GIB,2*GIB))
        self.assertFalse(admission(GIB,8*GIB,99));self.assertTrue(admission(GIB,4*GIB,30))
        self.assertFalse(admission(5*GIB,32*GIB,0))
    def launch(self,code,timeout=3):
        actual=subprocess.Popen
        def child(args,**kwargs):
            self.assertIn('-I',args);self.assertEqual(args[-2],str(self.model))
            self.assertEqual(kwargs['env']['HF_HUB_OFFLINE'],'1')
            self.assertNotIn('shell',kwargs)
            return actual([sys.executable,'-I','-c',code],**kwargs)
        with patch('multimodal_assistant.local_chat.memory',return_value=(8*GIB,8*GIB,0)),patch('multimodal_assistant.local_chat.subprocess.Popen',side_effect=child):
            return ChatJob(self.config,[('سؤال','جواب')],'ايه الذاكرة',timeout=timeout)
    def test_actual_child_pipes_and_completion(self):
        job=self.launch('import json,sys; m=json.load(sys.stdin); assert m[-1]["role"]=="user"; assert len(m)==4; print(json.dumps("انزل تحت"))')
        self.assertTrue(job.finished.wait(5));self.assertEqual(job.result,'انزل تحت')
        self.assertIsNotNone(job.process.poll());self.assertFalse(job.running)
    def test_actual_child_timeout_is_reaped(self):
        job=self.launch('import time; time.sleep(10)',timeout=.2)
        self.assertTrue(job.finished.wait(5));self.assertEqual(job.error,'local-model-timeout')
        self.assertIsNotNone(job.process.poll());self.assertIsNone(job.result)
    def test_actual_child_cancel_is_reaped(self):
        job=self.launch('import time; time.sleep(10)');job.cancel()
        self.assertTrue(job.finished.wait(5));self.assertIsNotNone(job.process.poll())
        self.assertTrue(job.cancelled.is_set());self.assertIsNone(job.result)
    def test_invalid_child_result_is_not_used(self):
        for code in ('print("not json")','import json;print(json.dumps({"action":"close"}))','print("x"*5000)'):
            job=self.launch(code);self.assertTrue(job.finished.wait(5));self.assertIsNone(job.result)
    def test_low_memory_does_not_start_child(self):
        with patch('multimodal_assistant.local_chat.memory',return_value=(8*GIB,GIB,0)),patch('multimodal_assistant.local_chat.subprocess.Popen') as spawn:
            job=ChatJob(self.config,[],'ايه الذكاء')
            self.assertTrue(job.finished.is_set());self.assertEqual(job.error,'resource-budget');spawn.assert_not_called()
    def test_real_worker_adapter_contract_with_mock_llama(self):
        from multimodal_assistant import local_chat_worker
        llama=MagicMock();llama.return_value.create_chat_completion.return_value={'choices':[{'message':{'content':'إجابة'}}]}
        raw=json.dumps(bounded_messages([],'ايه الذاكرة')).encode()
        output=io.StringIO()
        with patch.dict(sys.modules,{'llama_cpp':types.SimpleNamespace(Llama=llama)}),patch.object(sys,'argv',['worker',str(self.model),'2']),patch.object(sys,'stdin',types.SimpleNamespace(buffer=io.BytesIO(raw))),redirect_stdout(output):
            self.assertEqual(local_chat_worker.main(),0)
        self.assertEqual(json.loads(output.getvalue()),'إجابة')
        self.assertEqual(llama.call_args.kwargs['n_gpu_layers'],0)
        self.assertEqual(llama.call_args.kwargs['n_threads'],2)
        llama.return_value.close.assert_called_once()


class ResourceAndDiscoveryTests(unittest.TestCase):
    def test_manual_profile_is_ceiling_and_pressure_demotes(self):
        monitor=ResourceMonitor()
        self.assertEqual(effective_camera_profile(monitor,'Balanced',32*GIB,10*GIB,10),'Balanced')
        self.assertEqual(effective_camera_profile(monitor,'Performance',32*GIB,GIB,10),'Eco')
        self.assertEqual(effective_camera_profile(monitor,'Performance',32*GIB,10*GIB,10),'Eco')
        self.assertTrue(conversation_pressure(GIB));self.assertFalse(conversation_pressure(None))
    def test_broader_grammar_still_requires_complete_positive_utterance(self):
        for phrase,canonical in [('انزل شوية كمان','انزل تحت'),('رجعني للصفحة اللي فاتت','الصفحة السابقة'),('قرب الزوم','كبر')]:
            self.assertEqual(canonical_phrase(phrase),canonical)
        for phrase in ('مش انزل شوية كمان','انزل شوية كمان؟','قرب الزوم وبعدين اقفل'):
            self.assertIsNone(canonical_phrase(phrase))
    def test_scan_finds_local_candidates_without_approval(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);folder=root/'Vendor';folder.mkdir()
            for name in ('Editor.exe','setup.exe','cmd.exe','readme.txt'):(folder/name).write_bytes(b'MZfake')
            self.assertEqual(discover_install_executables([root]),(('editor',folder/'Editor.exe'),))
            self.assertEqual(discover_install_executables([root],depth=0),())
            with self.assertRaises(ValueError):discover_install_executables([root],limit=0)
    @unittest.skipIf(os.name=='nt','portable symlink fixture; native reparse test separate')
    def test_scan_does_not_follow_symlink(self):
        with tempfile.TemporaryDirectory() as td,tempfile.TemporaryDirectory() as ext:
            root=Path(td);other=Path(ext);(other/'Editor.exe').write_bytes(b'MZfake')
            (root/'link').symlink_to(other,target_is_directory=True)
            self.assertEqual(discover_install_executables([root]),())


class NativeReadbackTests(unittest.TestCase):
    def setUp(self):
        self.backend=NativeDesktop.__new__(NativeDesktop)
        self.backend.available=True;self.backend._observation=None
        self.backend.emergency_pressed=lambda:False
        self.backend._visible_window_for_pid=MagicMock(return_value=False)
        self.backend._original_window_absent=MagicMock(return_value=False)
    def test_launch_requires_live_matching_window(self):
        p=MagicMock(pid=22);p.poll.return_value=None
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=100):self.backend._observe('launch',p)
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=100.1):self.assertIsNone(self.backend.poll_observation())
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=100.3):self.assertIsNone(self.backend.poll_observation())
        self.backend._visible_window_for_pid.return_value=True
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=101):
            self.assertEqual(self.backend.poll_observation().kind,'observed')
        self.backend._visible_window_for_pid.assert_called_with(22);self.assertIsNone(self.backend._observation)
    def test_delegated_or_exited_process_is_not_verified(self):
        p=MagicMock(pid=22);p.poll.return_value=0
        self.backend._visible_window_for_pid.return_value=True
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=100):self.backend._observe('launch',p)
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=101):self.assertIsNone(self.backend.poll_observation())
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=106):self.assertEqual(self.backend.poll_observation().kind,'unverified')
    def test_close_observation_does_not_claim_saved_data(self):
        target=Window(1,2,'notepad')
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=100):self.backend._observe('close',target)
        self.backend._original_window_absent.return_value=True
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=101):
            result=self.backend.poll_observation();self.assertEqual(result.kind,'observed');self.assertIn('save-state-unverified',result.message)
    def test_late_observation_never_upgrades_old_action(self):
        target=Window(1,2,'notepad')
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=100):self.backend._observe('close',target)
        self.backend._original_window_absent.return_value=True
        with patch('multimodal_assistant.win_desktop.time.monotonic',return_value=200):
            self.assertEqual(self.backend.poll_observation().kind,'unverified')
        self.backend._original_window_absent.assert_not_called()
    def test_stop_cancels_readback_and_never_reexecutes(self):
        from test_desktop_control import Fake
        b=Fake();b.poll_observation=MagicMock(return_value=DesktopResult('observed','verified'))
        b.cancel_observation=MagicMock();s=DesktopSession(b);s.enable(True)
        self.assertEqual(s.pump().kind,'observed');self.assertFalse(b.calls)
        s.stop();self.assertIsNone(s.pump());self.assertFalse(b.calls);self.assertGreaterEqual(b.cancel_observation.call_count,2)


class FactMemoryTests(unittest.TestCase):
    setUp=ChatRouting.setUp
    say=ChatRouting.say
    def test_explicit_consent_persistence_and_recall_never_execute(self):
        self.assertEqual(self.say('افتكر إن اللون المفضل هو أزرق').kind,'fact_proposed')
        self.assertFalse(self.c.memory.path.exists())
        self.assertEqual(self.say('احفظ المعلومة').kind,'fact_saved')
        from multimodal_assistant.voice_memory import VoiceMemory
        other=VoiceMemory(self.c.memory.path)
        self.assertEqual(other.recall_fact('اللون المفضل'),'أزرق')
        self.assertEqual(self.say('استرجع اللون المفضل').message,'أزرق')
        self.assertIsNone(self.c.pending_action);self.assertEqual(self.c.tick(),[])
    def test_fact_value_cannot_become_command(self):
        self.say('افتكر إن المثال هو انزل تحت');self.say('احفظ المعلومة')
        self.assertEqual(self.say('استرجع المثال').kind,'fact_recalled')
        self.assertEqual(self.c.memory.resolve('المثال'),'المثال')
        self.assertIsNone(self.c.pending_action)
    def test_recordings_cannot_read_or_write_facts(self):
        self.assertEqual(self.say('افتكر إن اللون هو أخضر','wav').kind,'rejected')
        self.say('افتكر إن اللون هو أخضر')
        self.assertEqual(self.say('احفظ المعلومة','wav').kind,'rejected')
        self.assertFalse(self.c.memory.path.exists());self.say('احفظ المعلومة')
        self.assertEqual(self.say('استرجع اللون','wav').kind,'rejected')
    def test_alias_and_fact_consent_are_separate(self):
        self.say('افتكر إن اللون هو أخضر')
        self.assertEqual(self.say('احفظ التعبير').kind,'memory_cancelled')
        self.assertFalse(self.c.memory.path.exists())
        self.say('احفظ زحزح الورقة بمعنى انزل تحت')
        self.assertEqual(self.say('احفظ المعلومة').kind,'memory_cancelled')
        self.assertFalse(self.c.memory.path.exists())
    def test_expired_fact_and_old_capture_cannot_save_new_one(self):
        self.say('افتكر إن اللون هو أخضر');old=self.c.audio_context()
        self.case.now+=16
        self.assertNotEqual(self.say('احفظ المعلومة').kind,'fact_saved')
        self.say('افتكر إن اللون هو أحمر')
        self.assertEqual(self.c.dispatch_captured_audio('احفظ المعلومة',timestamp=self.case.now,context=old).kind,'rejected')
        self.assertFalse(self.c.memory.path.exists())
    def test_readback_after_external_deletion_and_alias_preservation(self):
        from multimodal_assistant.voice_memory import VoiceMemory
        self.c.memory.save('زحزح الورقة','انزل تحت',confirmed=True)
        self.c.memory.save_fact('لون','أحمر',confirmed=True)
        other=VoiceMemory(self.c.memory.path);other.delete_fact('لون',confirmed=True)
        self.assertEqual(self.say('استرجع لون').kind,'fact_missing')
        self.assertEqual(self.c.memory.resolve('زحزح الورقة'),'انزل تحت')
        other.clear_facts(confirmed=True)
        self.assertEqual(self.c.memory.entries(),[('زحزح الورقة','انزل تحت')])
    def test_unapproved_direct_fact_write_rejected(self):
        with self.assertRaises(ValueError):self.c.memory.save_fact('لون','أزرق')
        with self.assertRaises(ValueError):self.c.memory.save_fact('لون','a\x00b',confirmed=True)
        with self.assertRaises(ValueError):self.c.memory.save('استرجع لون','انزل تحت',confirmed=True)
    def test_fact_feedback_identity_and_source(self):
        self.say('افتكر إن اللون هو أخضر');p=self.c.memory_proposal
        self.assertIsNone(self.c.hold_dialog_for_speech('memory_confirm',45))
        token=self.c.hold_dialog_for_speech('fact_confirm',45)
        self.assertIsNotNone(token);self.assertIsNot(self.c.memory_proposal,p)
        self.say('احفظ المعلومة')
        worker=_AudioWorker(lambda:None,self.c,queue.Queue(),session_role='standby')
        result=worker.dispatch('يا هيفو استرجع اللون',timestamp=self.case.now)
        self.assertEqual(result.kind,'session-wake-command');self.assertEqual(worker.reply_text,'أخضر')
        self.assertEqual(worker.reply_key,'fact_recalled')
    def test_stale_fact_reply_is_never_displayed_or_spoken(self):
        self.c.memory.save_fact('لون','أزرق',confirmed=True)
        worker=_AudioWorker(lambda:None,self.c,queue.Queue())
        self.assertEqual(worker.dispatch('استرجع لون',timestamp=self.case.now).kind,'fact_recalled')
        self.say('انزل تحت') # new turn before UI sees the fact
        app=AssistantDesktopApp.__new__(AssistantDesktopApp)
        app.controller=self.c;app._command_label=MagicMock();app.status=MagicMock();app._queue_speech=MagicMock()
        app._consume_fact_reply(worker)
        app._command_label.set.assert_not_called();app._queue_speech.assert_not_called()
        self.assertIsNone(worker.reply_text)
    def test_corrupted_fact_database_fails_closed(self):
        self.c.memory.save_fact('لون','أزرق',confirmed=True)
        self.c.memory.path.write_bytes(b'not sqlite')
        self.assertEqual(self.say('استرجع لون').kind,'memory_failed')
        self.assertIsNone(self.c.pending_action)
        self.assertEqual(self.c.memory.path.read_bytes(),b'not sqlite')
