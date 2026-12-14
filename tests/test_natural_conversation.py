import importlib.util
import io
import json
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch
from multimodal_assistant import local_chat_worker
from multimodal_assistant.local_chat import answer_text, bounded_messages, question, semantic_prompt
from multimodal_assistant.personality import Personality
import test_local_capability as baseline

class ConversationTests(unittest.TestCase):
    setUp=baseline.ChatRouting.setUp
    say=baseline.ChatRouting.say
    def test_chatty_requests_are_not_action_classification(self):
        for text in ('ممكن تحكيلي حاجة تضحك','عايزك تشرحلي الموضوع ببساطة','محتاجك تفهمني يعني ايه الرام'):
            self.assertIsNotNone(question(text)); self.assertIsNone(semantic_prompt(text))
            self.assertEqual(self.say(text).kind,'chat_requested'); self.assertEqual(len(self.c.chat_request),3)
            self.assertIsNone(self.c.pending_action)
        self.assertIsNone(semantic_prompt('ممكن نتكلم شوية'))
        self.assertEqual(self.say('ممكن نتكلم شوية').kind,'chat_requested')
        self.assertEqual(self.c.chat_request[3],'conversation')
        self.assertIsNotNone(semantic_prompt('عايزك تحرك المحتوى للجزء اللي تحت'))
    def test_social_uses_model_only_when_configured(self):
        self.assertEqual(self.say('إزيك').kind,'chat_requested')
        self.assertEqual(self.c.chat_request[3],'conversation')
        self.assertNotEqual(self.say('إزيك','wav').kind,'chat_requested')
        self.assertEqual(self.say('اسمك ايه').kind,'social')
        self.c.chat_enabled=False
        self.assertEqual(self.say('إزيك').kind,'social')
    def test_profile_is_in_conversation_only(self):
        profile=Personality('هيفو','أحمد','نعم')
        msgs=bounded_messages([('سؤال','رد')],'كمل',personality=profile)
        self.assertIn('أحمد',msgs[0]['content']);self.assertIn('هيفو',msgs[0]['content'])
        self.assertEqual(msgs[-1]['content'],'كمل');self.assertEqual(msgs[1]['content'],'سؤال')
        self.assertNotIn('أحمد',bounded_messages([],'عايزك تفتح المفكرة',semantic=True,personality=profile)[0]['content'])
    def test_unwanted_model_intro_vs_technical_question(self):
        reply='أنا نموذج لغة تم تدريبه على النصوص.'
        self.assertNotEqual(answer_text(reply,'احكيلي نكتة'),reply)
        self.assertEqual(answer_text(reply,'انت موديل ايه؟'),reply)
        self.assertEqual(answer_text('الرام ذاكرة مؤقتة.','يعني ايه الرام؟'),'الرام ذاكرة مؤقتة.')
    def test_sampling_separate_from_control(self):
        fake=MagicMock();fake.return_value.create_chat_completion.return_value={'choices':[{'message':{'content':'رد'}}]}
        data=b''.join((json.dumps(x)+'\n').encode() for x in [bounded_messages([],'إزيك'),bounded_messages([],'عايزك تفتح المفكرة',semantic=True)])
        with patch.dict(sys.modules,{'llama_cpp':types.SimpleNamespace(Llama=fake)}),patch.object(sys,'argv',['worker','model.gguf','2','--resident']),patch.object(sys,'stdin',types.SimpleNamespace(buffer=io.BytesIO(data))),redirect_stdout(io.StringIO()):
            self.assertEqual(local_chat_worker.main(),0)
        first,second=fake.return_value.create_chat_completion.call_args_list
        self.assertEqual(first.kwargs['temperature'],.7);self.assertEqual(second.kwargs['temperature'],.1)
    def test_permission_denial_is_not_conversation(self):
        from multimodal_assistant.desktop_control import DesktopSession
        self.c.desktop=DesktopSession(MagicMock(),clock=lambda:self.case.now)
        self.assertEqual(self.say('افتح الحاسبة').message,'desktop_permission')
        self.assertIsNone(self.c.chat_request)
        self.assertIsNone(self.c.desktop.pending)
        self.assertIsNotNone(semantic_prompt('محتاج برنامج الحاسبة'))
        self.assertIsNone(semantic_prompt('مش محتاج برنامج الحاسبة'))
        self.assertEqual(self.say('ازاي افتح الحاسبة').kind,'chat_requested')

    def test_next_chunk_is_prepared_during_playback(self):
        import threading
        spec=importlib.util.spec_from_file_location('natural_cache',Path(__file__).resolve().parents[1]/'scripts'/'build_kemetone_cache.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        second=threading.Event(); order=[]
        first=("النهارده الجو جميل "*5).strip()+"."
        last=("أنا معاك وهنحل الموضوع "*3).strip()+"."
        def synth(part):
            if 'معاك' in part:second.set()
            return part.encode()
        def play(pcm):
            order.append(pcm.decode())
            if len(order)==1:self.assertTrue(second.wait(2))
        engine=MagicMock();engine.synthesize.side_effect=synth
        out=io.StringIO();mod.serve_speech(engine,play,io.BytesIO(json.dumps({'conversation':first+' '+last}).encode()+b'\n'),out)
        self.assertEqual(order,[first,last]);self.assertEqual(out.getvalue(),'true\n')

    def test_conversation_playback_starts_before_second_synthesis(self):
        spec=importlib.util.spec_from_file_location('natural_cache',Path(__file__).resolve().parents[1]/'scripts'/'build_kemetone_cache.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        order=[]
        first=("النهارده الجو جميل "*5).strip()+"."
        last=("أنا معاك وهنحل الموضوع "*3).strip()+"."
        engine=MagicMock();engine.synthesize.side_effect=lambda part: (order.append('synth'),b'pcm')[1]
        play=lambda pcm:order.append('play')
        out=io.StringIO();mod.serve_speech(engine,play,io.BytesIO(json.dumps({'conversation':first+' '+last}).encode()+b'\n'),out)
        self.assertEqual(order.count('synth'),2);self.assertEqual(order.count('play'),2);self.assertEqual(order[0],'synth');self.assertEqual(order[-1],'play');self.assertEqual(out.getvalue(),'true\n')
        order.clear();out=io.StringIO();engine.synthesize.side_effect=[b'pcm',ValueError('late')]
        mod.serve_speech(engine,play,io.BytesIO(json.dumps({'conversation':first+' '+last}).encode()+b'\n'),out)
        self.assertEqual(order,['play']);self.assertEqual(out.getvalue(),'')
