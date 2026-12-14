import io
import json
import os
import struct
import sys
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch
from multimodal_assistant.resident_worker import ResidentWorker
from multimodal_assistant.neural_voice import speech_segments, valid_arabic_text
from multimodal_assistant.runtime_metrics import VoiceGate
from multimodal_assistant.voice_session import split_wake_command
from multimodal_assistant.natural_intent import canonical_phrase
from multimodal_assistant import local_chat_worker


class ResidentTests(unittest.TestCase):
    def setUp(self):
        self.pool=ResidentWorker(idle_seconds=.02)
        self.addCleanup(self.pool.abort)
        self.env=os.environ.copy()
        self.args=[sys.executable,'-I','-c','import sys,os,json,time\nfor line in sys.stdin:\n v=json.loads(line)\n if v=="slow": time.sleep(30)\n if v=="bad": print("not-json",flush=True); continue\n print(json.dumps([os.getpid(),v]),flush=True)']
    def request(self,value,timeout=2):
        r=self.pool.submit(self.args,self.env,value,timeout)
        self.assertTrue(r.finished.wait(4))
        return r
    def test_reuse_actual_child_and_idle_evict(self):
        a=self.request('first'); b=self.request('second')
        self.assertEqual(a.value[0],b.value[0]);self.assertEqual(b.value[1],'second')
        time.sleep(.03);self.pool.expire();self.assertIsNotNone(a.process.poll())
        c=self.request('third');self.assertIsNot(c.process,a.process)
    def test_timeout_reaps_then_recovers(self):
        a=self.request('slow',.15);self.assertEqual(a.error,'local-model-timeout');self.assertIsNotNone(a.process.poll())
        self.assertEqual(self.request('next').value[1],'next')
    def test_cancel_reaps_and_stale_cancel_does_not_kill_next(self):
        a=self.request('old');b=self.pool.submit(self.args,self.env,'slow',2)
        a.kill();self.assertIsNone(b.process.poll());b.kill();self.assertTrue(b.finished.wait(4));self.assertIsNotNone(b.process.poll())
        self.assertEqual(self.request('next').value[1],'next')
    def test_invalid_frame_fails_and_restarts(self):
        a=self.request('bad');self.assertEqual(a.returncode,1);self.assertIsNotNone(a.process.poll())
        self.assertEqual(self.request('valid').value[1],'valid')
    def test_pressure_evicts_idle_not_in_flight(self):
        a=self.request('a');self.pool.expire(True);self.assertIsNotNone(a.process.poll())
        b=self.pool.submit(self.args,self.env,'slow',2);self.pool.expire(True);self.assertIsNone(b.process.poll());b.kill();self.assertTrue(b.finished.wait(4))
    def test_only_one_request_in_flight(self):
        b=self.pool.submit(self.args,self.env,'slow',2)
        with self.assertRaises(RuntimeError): self.pool.submit(self.args,self.env,'second',2)
        b.kill();self.assertTrue(b.finished.wait(4))
    def test_chat_adapter_constructs_model_once(self):
        import types
        fake=MagicMock();fake.return_value.create_chat_completion.return_value={'choices':[{'message':{'content':'تمام'}}]}
        line=json.dumps([{'role':'system','content':'test'},{'role':'user','content':'hello'}]).encode()+b'\n'
        output=io.StringIO()
        with patch.dict(sys.modules,{'llama_cpp':types.SimpleNamespace(Llama=fake)}),patch.object(sys,'argv',['worker','model.gguf','2','--resident']),patch.object(sys,'stdin',types.SimpleNamespace(buffer=io.BytesIO(line*2))),redirect_stdout(output):
            self.assertEqual(local_chat_worker.main(),0)
        self.assertEqual([json.loads(x) for x in output.getvalue().splitlines()],['تمام','تمام']);fake.assert_called_once();self.assertEqual(fake.return_value.create_chat_completion.call_count,2)
        fake.return_value.close.assert_called_once()

class SpeechAndIntentTests(unittest.TestCase):
    def test_mixed_speech_and_long_text(self):
        text=('الرام RAM عندك 32 GB، و CPU شغال بنسبة ٤٠٪. ')*6
        parts=speech_segments(text)
        self.assertGreater(len(parts),1);self.assertTrue(all(valid_arabic_text(p) for p in parts));self.assertIn('جيجا بايت',' '.join(parts));self.assertIn('سي بي يو',' '.join(parts));self.assertIn('في المية',' '.join(parts));self.assertIn('اتنين وتلاتين',' '.join(parts))
    def test_resident_tts_two_requests_and_failed_segment_no_playback(self):
        import importlib.util
        from pathlib import Path
        spec=importlib.util.spec_from_file_location('cache_builder',Path(__file__).resolve().parents[1]/'scripts'/'build_kemetone_cache.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        engine=MagicMock();engine.synthesize.return_value=b'pcm';play=MagicMock();output=io.StringIO()
        data=b'{"key":"wake"}\n'+json.dumps({'text':'الرام 32 GB'}).encode()+b'\n'
        mod.serve_speech(engine,play,io.BytesIO(data),output)
        self.assertEqual(output.getvalue().splitlines(),['true','true']);self.assertEqual(engine.synthesize.call_count,2);self.assertEqual(play.call_count,2)
        engine.synthesize.side_effect=[b'pcm',ValueError('failed')];play.reset_mock();output=io.StringIO()
        data=json.dumps({'text':'أهلا. تمام.'}).encode()+b'\n'
        mod.serve_speech(engine,play,io.BytesIO(data),output)
        play.assert_not_called();self.assertEqual(output.getvalue(),'')
    def test_unsupported_control_and_length(self):
        for bad in ('abc','نص\u202e','ن'*641):
            with self.assertRaises(ValueError):speech_segments(bad)
    def test_impulse_does_not_arm(self):
        g=VoiceGate();g.feed(struct.pack('<h',10000)*320,16000);self.assertFalse(g.speech)
        g.feed(bytes(640),16000);self.assertFalse(g.speech)
        for i in range(5):g.feed(struct.pack('<h',5000)*320,16000)
        self.assertTrue(g.speech)
    def test_wake_alias_never_executes_command_tail(self):
        self.assertEqual(split_wake_command('يا هيفوه'),'');self.assertIsNone(split_wake_command('يا هيفوه افتح المفكرة'));self.assertIsNone(split_wake_command('مش يا هيفوه'));self.assertIsNone(split_wake_command('يا هيفوه','سامي'))
    def test_closed_natural_grammar(self):
        self.assertEqual(canonical_phrase('محتاجك تجيبلي المفكرة'),'افتح المفكرة')
        self.assertEqual(canonical_phrase('محتاجك جيبلي المفكرة'),'افتح المفكرة')
        self.assertIsNone(canonical_phrase('مش محتاجك جيبلي المفكرة'));self.assertIsNone(canonical_phrase('هاتلي المفكرة وبعدين كروم'))
