"""Completion-gate regressions: substitute processes/data, not native acceptance."""
import io,json,os,struct,sys,tempfile,threading,time,unittest,subprocess,types
from pathlib import Path
from unittest.mock import patch,MagicMock
from contextlib import redirect_stdout
from multimodal_assistant.local_chat import (semantic_prompt,semantic_reply,bounded_messages,learn_prompt,learn_reply,validate_fact_candidate,ChatJob,ChatConfig,GIB)
from multimodal_assistant.voice_memory import fact_request,VoiceMemory
from multimodal_assistant.gpu_budget import GPUProbe,GPUReading,parse_reading,gpu_layers,gpu_pressure
from multimodal_assistant.shortcut_candidates import local_executable_path,discover_shortcut_executables
from multimodal_assistant.media_worker import button_state,change_playback
from multimodal_assistant.media_job import MediaJob
from multimodal_assistant.win_desktop import NativeDesktop,Window
from multimodal_assistant.desktop_control import DesktopSession,DesktopAction
import test_local_capability as previous_tests

UUID='GPU-12345678-1234-1234-1234-123456789abc'

class LanguageCompletion(unittest.TestCase):
    setUp=previous_tests.ChatRouting.setUp;say=previous_tests.ChatRouting.say
    def test_unknown_request_suggests_without_execution(self):
        r=self.say('عايزك تحرك المحتوى للجزء اللي تحت');self.assertEqual(r.kind,'chat_requested')
        self.assertEqual(self.c.chat_request[3],'semantic');self.assertIsNone(self.c.pending_action);self.assertEqual(self.c.tick(),[])
        self.assertEqual(semantic_reply('DOWN'),'لو ده قصدك، قول: انزل تحت')
        self.assertIsNone(semantic_reply('DOWN; STOP'));self.assertIsNone(semantic_reply('وقف'))
    def test_negation_and_multiaction_do_not_get_semantic_suggestion(self):
        for text in ('عايزك مش تنزل','عايزك تنزل وبعدين اقفل','لو سمحت متعملش كده','عايزك تنزل؟','عايزك "تنزل"'):
            self.assertIsNone(semantic_prompt(text),text)
            self.say(text);self.assertIsNone(self.c.pending_action)
            self.assertNotEqual(self.c.chat_request[3],'semantic')
    def test_plain_unknown_is_read_only_conversation(self):
        self.assertEqual(self.say('النهاردة يوم جميل').kind,'chat_requested');self.assertEqual(self.c.chat_request[3],'conversation')
        self.assertIsNone(self.c.pending_action)
    def test_wav_cannot_access_new_model_paths(self):
        for text in ('عايزك تحرك المحتوى','النهاردة يوم جميل','أنا بحب القهوة'):
            self.assertNotEqual(self.say(text,'wav').kind,'chat_requested');self.assertIsNone(self.c.chat_request)
    def test_known_commands_unchanged(self):
        self.assertEqual(self.say('لو سمحت اعمل سكرول لتحت').kind,'staged');self.assertIsNone(self.c.chat_request)
    def test_model_fact_only_after_explicit_consent(self):
        text='أنا بحب القهوة';self.assertEqual(self.say(text).kind,'chat_requested');r=self.c.chat_request
        self.assertEqual(r[3],'learn');self.assertTrue(self.c.offer_model_fact(*r[:3],('المشروب المفضل','القهوة')))
        self.assertIsNone(self.c.memory.recall_fact('المشروب المفضل'))
        self.assertEqual(self.say('احفظ المعلومة','audio').message,'model-fact-requires-audible-readback-or-typed-consent')
        self.assertEqual(self.say('احفظ المعلومة').kind,'fact_saved');self.assertEqual(self.c.memory.recall_fact('المشروب المفضل'),'القهوة')
    def test_audible_model_fact_readback_allows_live_consent(self):
        self.say('أنا بحب القهوة');r=self.c.chat_request
        self.assertTrue(self.c.offer_model_fact(*r[:3],('المشروب المفضل','القهوة')))
        token=self.c.hold_dialog_for_speech('fact_confirm',45);self.c.finish_dialog_speech(token,audible=True)
        self.assertEqual(self.say('احفظ المعلومة','audio').kind,'fact_saved')
    def test_failed_readback_never_enables_live_consent(self):
        self.say('أنا بحب القهوة');r=self.c.chat_request;self.c.offer_model_fact(*r[:3],('المشروب المفضل','القهوة'))
        token=self.c.hold_dialog_for_speech('fact_confirm',45);self.c.finish_dialog_speech(token,audible=False)
        self.assertFalse(self.c.memory_proposal.audible);self.assertNotEqual(self.say('احفظ المعلومة','audio').kind,'fact_saved')
    def test_stale_or_fabricated_fact_rejected(self):
        self.say('أنا بحب القهوة');r=self.c.chat_request
        self.assertFalse(self.c.offer_model_fact(*r[:3],('المشروب المفضل','الشاي')))
        self.assertFalse(self.c.offer_model_fact(*r[:3],('كلمة السر','القهوة')))
        self.assertFalse(self.c.offer_model_fact(*r[:3],('الهواية','أنا')))
        self.say('ازاي الحال');self.assertFalse(self.c.offer_model_fact(*r[:3],('المشروب المفضل','القهوة')))
        self.assertIsNone(self.c.memory_proposal)
    def test_model_fact_not_accepted_from_recording_or_old_token(self):
        self.say('أنا بحب القهوة');r=self.c.chat_request;self.c.offer_model_fact(*r[:3],('المشروب المفضل','القهوة'))
        token=self.c.hold_dialog_for_speech('fact_confirm',45);self.assertNotEqual(self.say('احفظ المعلومة','wav').kind,'fact_saved')
        self.say('الغاء');self.c.finish_dialog_speech(token,audible=True);self.assertIsNone(self.c.memory_proposal)
    def test_natural_preference_and_generic_recall(self):
        self.assertEqual(self.say('مشروبي المفضل هو شاي').kind,'fact_proposed')
        self.assertEqual(self.say('احفظ المعلومة').kind,'fact_saved')
        self.assertEqual(self.say('فاكر مشروبي المفضل؟').message,'شاي')
        self.assertEqual(self.say('افتكر إن اسم المشروع هو هيفو').kind,'fact_proposed');self.say('احفظ المعلومة')
        self.assertEqual(self.say('فاكر اسم المشروع؟').message,'هيفو')
        self.assertIsNone(fact_request('مشروبي المفضل ايه'));self.assertIsNone(fact_request('مشروبي المفضل مش شاي'))
    def test_learn_strict_schema_literal_anchor_and_context(self):
        prompt='أنا بحب القهوة';value=json.dumps({'reply':'تمام','fact':{'key':'المشروب المفضل','value':'القهوة'}},ensure_ascii=False)
        self.assertEqual(learn_reply(value,prompt),('تمام',('المشروب المفضل','القهوة')))
        self.assertEqual(learn_reply('not json',prompt),(None,None))
        self.assertIsNone(validate_fact_candidate({'key':'المشروب المفضل','value':'قهوة'},prompt))
        self.assertIsNone(learn_prompt('أنا بحب القهوة وبعدين الشاي'))
        self.assertEqual(len(bounded_messages([('old','old')],prompt,learn=True)),2)
        self.assertEqual(len(bounded_messages([('old','old')],prompt,semantic=True)),2)

class ModelChildCompletion(unittest.TestCase):
    def test_real_substitute_structured_fact_and_semantic(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'m.gguf';p.write_bytes(b'GGUFx');cfg=ChatConfig(Path(sys.executable).resolve(),p)
            real=subprocess.Popen
            for mode,out,expected in [('semantic','DOWN','لو ده قصدك، قول: انزل تحت'),('learn',json.dumps({'reply':'تمام','fact':{'key':'المشروب المفضل','value':'القهوة'}},ensure_ascii=False),'تمام')]:
                code='import json,sys; json.load(sys.stdin); print(json.dumps('+repr(out)+'))'
                with patch('multimodal_assistant.local_chat.memory',return_value=(16*GIB,8*GIB,0)),patch('multimodal_assistant.local_chat.subprocess.Popen',side_effect=lambda args,**kw:real([sys.executable,'-I','-c',code],**kw)):
                    job=ChatJob(cfg,[],'أنا بحب القهوة',semantic=mode=='semantic',learn=mode=='learn')
                    self.assertTrue(job.finished.wait(5));self.assertEqual(job.result,expected);self.assertIsNotNone(job.process.poll())
                    if mode=='learn':self.assertEqual(job.proposed_fact,('المشروب المفضل','القهوة'))
    def test_optional_gpu_environment_and_worker_cpu_fallback(self):
        from multimodal_assistant import local_chat_worker
        llama=MagicMock();llama.return_value.create_chat_completion.return_value={'choices':[{'message':{'content':'إجابة'}}]}
        for support,expected in ((False,0),(True,-1)):
            raw=json.dumps(bounded_messages([],'question')).encode()
            with patch.dict(sys.modules,{'llama_cpp':types.SimpleNamespace(Llama=llama,llama_supports_gpu_offload=lambda:support)}),patch.dict(os.environ,{'HIVO_INTERNAL_GPU_LAYERS':'-1'}),patch.object(sys,'argv',['worker','model.gguf','2']),patch.object(sys,'stdin',types.SimpleNamespace(buffer=io.BytesIO(raw))),redirect_stdout(io.StringIO()):self.assertEqual(local_chat_worker.main(),0)
            self.assertEqual(llama.call_args.kwargs['n_gpu_layers'],expected)

class GPUCompletion(unittest.TestCase):
    def test_parse_only_sole_valid_reading(self):
        x=parse_reading(UUID+', 4096, 3000, 10');self.assertEqual(x,GPUReading(UUID,4096,3000,10))
        for bad in ('',UUID+', 4096, N/A, 10',UUID+', 4096, 5000, 0',UUID+', 4096, 3000, 101',UUID+', 4096, 3000, 10\n'+UUID+', 4096, 3000, 10','GPU-'+('-'*36)+', 4096, 3000, 10'):
            self.assertIsNone(parse_reading(bad),bad)
    def test_budget_requires_opt_in_slack_and_idle_gpu(self):
        ok=GPUReading(UUID,4096,3500,10)
        self.assertEqual(gpu_layers(GIB,ok),0);self.assertEqual(gpu_layers(GIB,ok,enabled=True),-1)
        self.assertEqual(gpu_layers(2*GIB,ok,enabled=True),0);self.assertEqual(gpu_layers(GIB,None,enabled=True),0)
        self.assertEqual(gpu_layers(GIB,GPUReading(UUID,4096,3500,90),enabled=True),0)
        self.assertTrue(gpu_pressure(GPUReading(UUID,4096,200,2)));self.assertFalse(gpu_pressure(None))
    def test_probe_stale_closed_single_worker(self):
        now=[100.];release=threading.Event();calls=[]
        def sample():calls.append(1);release.wait(2);return GPUReading(UUID,4096,3000,10)
        p=GPUProbe(clock=lambda:now[0],sampler=sample);p.poll();p.poll();self.assertTrue(p.running);self.assertIsNone(p.current())
        release.set();p._thread.join(3);self.assertEqual(len(calls),1);self.assertIsNotNone(p.current())
        now[0]+=9;self.assertIsNone(p.current());p.close();p.poll();self.assertEqual(len(calls),1)

class MediaCompletion(unittest.TestCase):
    def btn(self,label,pid=7):
        b=MagicMock();b.element_info=types.SimpleNamespace(name=label,process_id=pid);b.is_enabled.return_value=True;b.is_visible.return_value=True;return b
    def test_idempotent_play_and_pause_never_invoke(self):
        for label,state in [('Pause','playing'),('Play','not-playing')]:
            b=self.btn(label);self.assertEqual(change_playback(state,7,lambda:[b],lambda:True),'already-observed');b.invoke.assert_not_called()
    def test_directional_change_readback_once(self):
        for label,after,desired in [('Play','Pause','playing'),('Pause','Play','not-playing')]:
            b=self.btn(label);b.invoke.side_effect=lambda:setattr(b.element_info,'name',after)
            self.assertEqual(change_playback(desired,7,lambda:[b],lambda:True),'observed');b.invoke.assert_called_once()
    def test_ambiguous_other_process_and_hidden_rejected(self):
        b=self.btn('Play');other=self.btn('Play',8);hidden=self.btn('Play');hidden.is_visible.return_value=False
        self.assertEqual(button_state([b,other,hidden],7)[0],'not-playing')
        self.assertEqual(change_playback('playing',7,lambda:[b,self.btn('Play')],lambda:True),'state-unavailable');b.invoke.assert_not_called()
    def test_target_loss_before_action_and_no_retry_after_unverified(self):
        b=self.btn('Play');checks=iter([True,False]);self.assertEqual(change_playback('playing',7,lambda:[b],lambda:next(checks)),'target-changed');b.invoke.assert_not_called()
        self.assertEqual(change_playback('playing',7,lambda:[b],lambda:True,sleep=lambda _:None),'effect-unverified');b.invoke.assert_called_once()
    def test_desktop_staging_requires_opt_in_and_vlc(self):
        from test_release_audit import Backend
        b=Backend();b.media_available=lambda:True;b.active=lambda:Window(1,2,'vlc')
        s=DesktopSession(b);s.enable(True)
        self.assertEqual(s.text('شغل الفيديو','wav').kind,'rejected');self.assertIsNone(s.pending)
        self.assertEqual(s.text('شغل الفيديو','typed').kind,'staged');self.assertEqual(s.pending[0],DesktopAction('media_play'));s.pump()
        b.active=lambda:Window(1,2,'chrome');self.assertEqual(s.text('وقف الفيديو','typed').kind,'rejected')
    def test_real_media_child_timeout_and_reap(self):
        real=subprocess.Popen;target=Window(1,2,'vlc')
        with patch('multimodal_assistant.media_job.subprocess.Popen',side_effect=lambda args,**kw:real([sys.executable,'-I','-c','import time;time.sleep(10)'],**kw)):
            job=MediaJob(target,'playing','vlc.exe',timeout=.15);self.assertTrue(job.finished.wait(4));self.assertEqual(job.result,'effect-unverified');self.assertIsNotNone(job.process.poll())
    def test_native_media_poll_observed_or_cancelled(self):
        b=NativeDesktop.__new__(NativeDesktop);b.available=True;b._observation=None;target=Window(1,2,'vlc');b.active=lambda:target;b.emergency_pressed=lambda:False
        job=MagicMock(target=target,desired='playing',result='observed');job.finished.is_set.return_value=True;job.cancelled.is_set.return_value=False;b._media_job=job
        self.assertEqual(b.poll_observation().message,'vlc-control-indicates-playing')
        b._media_job=job;job.cancelled.is_set.return_value=True;self.assertEqual(b.poll_observation().kind,'unverified')

class ShortcutCompletion(unittest.TestCase):
    def make(self,base=r'C:\Program Files\Vendor\App.exe',suffix='',flags=2,wide=False):
        h=bytearray(76);struct.pack_into('<I',h,0,76);h[4:20]=bytes.fromhex('0114020000000000c000000000000046');struct.pack_into('<I',h,20,flags)
        header=36 if wide else 28;volume=struct.pack('<IIII',17,3,0,16)+b'\0'
        a=base.encode('utf-16-le' if wide else 'ascii')+(b'\0\0' if wide else b'\0');z=suffix.encode('utf-16-le' if wide else 'ascii')+(b'\0\0' if wide else b'\0')
        bo=header+len(volume);so=bo+len(a);i=bytearray(header);struct.pack_into('<7I',i,0,so+len(z),header,1,header,bo,0,so)
        if wide:struct.pack_into('<2I',i,28,bo,so)
        return bytes(h+i+volume+a+z)
    def test_valid_ansi_unicode_and_suffix(self):
        self.assertEqual(local_executable_path(self.make()),r'C:\Program Files\Vendor\App.exe')
        self.assertEqual(local_executable_path(self.make(r'C:\Program Files\تطبيق.exe',wide=True)),r'C:\Program Files\تطبيق.exe')
        self.assertEqual(local_executable_path(self.make(r'C:\Program Files\Vendor','App.exe')),r'C:\Program Files\Vendor\App.exe')
    def test_args_elevation_network_traversal_invalid_rejected(self):
        for raw in (self.make(flags=2|0x20),self.make(flags=2|0x2000),self.make(r'\\server\share\a.exe'),self.make(r'C:\Program Files\..\a.exe'),self.make(r'C:\Program Files\a.exe:other'),self.make()[:-1],b'x'*300):
            self.assertIsNone(local_executable_path(raw))
    def test_fuzz_shortcut_parser_no_exception(self):
        import random
        rng=random.Random(42);good=self.make()
        for _ in range(300):
            data=bytearray(good)
            for i in range(rng.randrange(1,6)):data[rng.randrange(len(data))]=rng.randrange(256)
            local_executable_path(bytes(data))
    def test_scan_offers_path_only_and_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'App.lnk').write_bytes(self.make());(p/'Run.lnk').write_bytes(self.make(flags=0x22));(p/'other.lnk').symlink_to(p/'App.lnk')
            with patch('multimodal_assistant.approved_apps._safe_path',return_value=Path('approved.exe')) as check:
                self.assertEqual(discover_shortcut_executables([p],[p]),(('app',Path('approved.exe')),));check.assert_called_once()

if __name__=='__main__':unittest.main()
