import io,json,os,struct,sys,tempfile,time,unittest,types
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock,patch
from multimodal_assistant.local_chat import early_sentence, bounded_messages, target_action_evidence
from multimodal_assistant import local_chat_worker
from multimodal_assistant.resident_worker import ResidentWorker
from multimodal_assistant.gpu_budget import GPUReading,gpu_layers
from multimodal_assistant.gguf_metadata import block_count
from multimodal_assistant.barge_in import BargeIn,is_stop
from multimodal_assistant.egyptian_vowels import assist,bare
from multimodal_assistant.audio_input import AudioReadResult,AudioReadKind,AudioChunk
from multimodal_assistant.desktop_control import DesktopSession
from multimodal_assistant.win_desktop import Window
import test_local_capability as old

class StreamingTests(unittest.TestCase):
    def test_first_sentence_is_bounded_and_not_robot_identity(self):
        self.assertEqual(early_sentence('ده موضوع مهم فعلًا. لسه بكتب باقي الرد','إزيك؟'),'ده موضوع مهم فعلًا.')
        for value in ('أنا نموذج ذكاء اصطناعي. باقي الرد','ده موضوع مهم','ممكن نتكلم بس بس. لسه بكتب'):
            self.assertIsNone(early_sentence(value,'إزيك؟'))
    def test_worker_stream_emits_prefix_and_final(self):
        fake=MagicMock()
        def tokens():
            for x in ('ده موضوع مهم فعلًا.',' وعايز أعرف رأيك.'):
                yield {'choices':[{'delta':{'content':x},'finish_reason':None}]}
            yield {'choices':[{'delta':{},'finish_reason':'stop'}]}
        fake.return_value.create_chat_completion.side_effect=lambda **kw:tokens()
        request={'stream':True,'messages':bounded_messages([],'إيه رأيك؟')}
        raw=json.dumps(request).encode()+b'\n';output=io.StringIO()
        with patch.dict(sys.modules,{'llama_cpp':types.SimpleNamespace(Llama=fake)}),patch.object(sys,'argv',['worker','model.gguf','2','--resident']),patch.object(sys,'stdin',types.SimpleNamespace(buffer=io.BytesIO(raw))),redirect_stdout(output):
            self.assertEqual(local_chat_worker.main(),0)
        self.assertEqual([json.loads(x) for x in output.getvalue().splitlines()],[{'partial':'ده موضوع مهم فعلًا.'},'ده موضوع مهم فعلًا. وعايز أعرف رأيك.'])
        self.assertTrue(fake.return_value.create_chat_completion.call_args.kwargs['stream'])
    def test_real_ipc_early_frame_arrives_before_final(self):
        pool=ResidentWorker();self.addCleanup(pool.abort)
        code='import sys,time;sys.stdin.readline();print(\'{"partial":"first"}\',flush=True);time.sleep(.5);print(\'"first second"\',flush=True);sys.stdin.readline()'
        req=pool.submit([sys.executable,'-I','-c',code],os.environ.copy(),{},3,stream=True)
        end=time.monotonic()+2
        while req.partial is None and not req.finished.is_set() and time.monotonic()<end:time.sleep(.005)
        self.assertEqual(req.partial,'first');self.assertFalse(req.finished.is_set());self.assertTrue(req.finished.wait(3));self.assertEqual(req.value,'first second')
    def test_cancel_stream_discards_partial_and_final(self):
        pool=ResidentWorker();self.addCleanup(pool.abort)
        code='import sys,time;sys.stdin.readline();print(\'{"partial":"first"}\',flush=True);time.sleep(10)'
        req=pool.submit([sys.executable,'-I','-c',code],os.environ.copy(),{},3,stream=True)
        end=time.monotonic()+2
        while req.partial is None and time.monotonic()<end:time.sleep(.005)
        self.assertEqual(req.partial,'first');req.kill();self.assertTrue(req.finished.wait(3));self.assertIsNone(req.partial);self.assertIsNone(req.value)
    def test_reject_second_partial_as_final(self):
        pool=ResidentWorker();self.addCleanup(pool.abort)
        code='import sys;sys.stdin.readline();print(\'{"partial":"first"}\\n{"partial":"second"}\',flush=True)'
        req=pool.submit([sys.executable,'-I','-c',code],os.environ.copy(),{},3,stream=True)
        self.assertTrue(req.finished.wait(3));self.assertNotEqual(req.returncode,0);self.assertIsNone(req.partial)

class GPUAndSpeechTests(unittest.TestCase):
    def test_bounded_partial_budget(self):
        reading=GPUReading('GPU-00000000-0000-0000-0000-000000000001',4096,3500,10)
        size=2500000000
        self.assertGreater(gpu_layers(size,reading,enabled=True,blocks=36),0)
        self.assertLessEqual(gpu_layers(size,reading,enabled=True,blocks=36),18)
        self.assertEqual(gpu_layers(size,reading,enabled=False,blocks=36),0)
        self.assertEqual(gpu_layers(size,reading,enabled=True,blocks=100000),0)
    def test_gguf_metadata_and_malformed(self):
        def s(x):x=x.encode();return struct.pack('<Q',len(x))+x
        data=b'GGUF'+struct.pack('<IQQ',3,0,2)+s('general.architecture')+struct.pack('<I',8)+s('qwen3')+s('qwen3.block_count')+struct.pack('<II',4,36)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.gguf';path.write_bytes(data);self.assertEqual(block_count(path),36)
            for bad in (data[:-1],b'GGUF'+struct.pack('<IQQ',3,0,1000000000),b'bad'):
                path.write_bytes(bad);self.assertIsNone(block_count(path))
    def test_gpu_initialization_failure_retries_cpu(self):
        fake=MagicMock();cpu=MagicMock();cpu.create_chat_completion.return_value={'choices':[{'message':{'content':'تمام'},'finish_reason':'stop'}]}
        fake.side_effect=[RuntimeError('GPU out of memory'),cpu]
        raw=json.dumps(bounded_messages([],'hello')).encode();out=io.StringIO()
        with patch.dict(sys.modules,{'llama_cpp':types.SimpleNamespace(Llama=fake,llama_supports_gpu_offload=lambda:True)}),patch.dict(os.environ,{'HIVO_INTERNAL_GPU_LAYERS':'12'}),patch.object(sys,'argv',['worker','m.gguf','2']),patch.object(sys,'stdin',types.SimpleNamespace(buffer=io.BytesIO(raw))),redirect_stdout(out):self.assertEqual(local_chat_worker.main(),0)
        self.assertEqual([c.kwargs['n_gpu_layers'] for c in fake.call_args_list],[12,0]);self.assertEqual(json.loads(out.getvalue()),'تمام')
    def test_vowels_preserve_letters_and_explicit_marks(self):
        s='النهارده ممكن إِزَّيَّك حروف مجهولة'
        out=assist(s);self.assertEqual(bare(out),bare(s));self.assertIn('إِزَّيَّك',out);self.assertIn('مُمْكِن',out);self.assertEqual(assist(out),out)
    def test_stop_only_exact_and_high_confidence(self):
        def raw(text,conf=.95):return json.dumps({'text':text,'result':[{'word':w,'conf':conf} for w in text.split()]})
        self.assertTrue(is_stop(raw('وقف الرد')));self.assertTrue(is_stop(raw('اسكت لحظة')))
        for phrase in ('افتح المفكرة','ما توقفش الرد','وقف الرد وبعدها افتح الحاسبة','قول وقف الرد'):
            self.assertFalse(is_stop(raw(phrase)))
        self.assertFalse(is_stop(raw('وقف الرد',.4)));self.assertFalse(is_stop('{}'))
    def test_interrupt_worker_closes_and_reports_no_text(self):
        source=MagicMock();source.close.return_value=True;source.read.return_value=AudioReadResult(AudioReadKind.FRAME,AudioChunk(bytes(3200),16000,time.monotonic()))
        rec=MagicMock();rec.AcceptWaveform.return_value=True;rec.Result.return_value=json.dumps({'text':'وقف الرد','result':[{'word':'وقف','conf':.99},{'word':'الرد','conf':.99}]})
        worker=BargeIn(lambda:source,lambda rate:rec);worker.start();worker.thread.join(2)
        self.assertTrue(worker.detected.is_set());self.assertFalse(worker.running);source.close.assert_called_once();self.assertIsNone(worker.error)
    def test_interrupt_stopped_before_capture(self):
        source=MagicMock();source.close.return_value=True;worker=BargeIn(lambda:source,MagicMock());worker.request_stop();worker.start();worker.thread.join(2)
        source.start.assert_not_called();self.assertFalse(worker.detected.is_set())

class ConfirmedTargetTests(unittest.TestCase):
    setUp=old.ChatRouting.setUp;say=old.ChatRouting.say
    def offer(self):
        backend=MagicMock();backend.active.return_value=object();self.c.desktop=DesktopSession(backend,clock=lambda:self.case.now);self.c.desktop.enabled=True
        self.c.chat_epoch+=1;ident=(self.c.chat_epoch,self.c._audio_generation)
        prompt='محتاجك تنزل الصفحة شوية'
        self.assertTrue(target_action_evidence('DOWN',prompt));self.assertFalse(target_action_evidence('UP',prompt))
        reply=self.c.offer_model_action(*ident,prompt,'DOWN');self.assertIn('نفذ الاقتراح',reply);return backend
    def test_scroll_only_after_consent_and_fixed_window(self):
        backend=self.offer();self.assertIsNone(self.c.desktop.pending);self.assertEqual(self.say('نفذ الاقتراح').kind,'staged');self.assertEqual(self.c.desktop.pending[1],backend.active.return_value)
    def test_changed_window_rejected(self):
        backend=self.offer();backend.active.return_value=object();self.assertEqual(self.say('نفذ الاقتراح').kind,'rejected');self.assertIsNone(self.c.desktop.pending)
