import json, io, sys, types, threading, unittest
from unittest.mock import MagicMock,patch
from contextlib import redirect_stdout
from multimodal_assistant.local_chat import completed_reply, answer_text, exact_app_proposal, ChatJob, bounded_messages
from multimodal_assistant.natural_intent import canonical_phrase
from multimodal_assistant.neural_voice import speech_segments
from multimodal_assistant import local_chat_worker
from multimodal_assistant.desktop_control import DesktopSession
from multimodal_assistant.spoken_feedback import LocalSpeech
import test_local_capability as base

class QualityGuard(unittest.TestCase):
    def test_no_mid_sentence_truncation(self):
        self.assertIsNone(completed_reply('جملة مش كاملة','length'))
        self.assertEqual(completed_reply('أهلا بيك. وبعد كده','length'),'أهلا بيك.')
        self.assertIsNone(completed_reply('كلام '*100))
        self.assertEqual(completed_reply('أنا معاك','stop'),'أنا معاك')
    def test_worker_limits_and_rejects_incomplete_output(self):
        fake=MagicMock();fake.return_value.create_chat_completion.side_effect=[{'choices':[{'message':{'content':'مش كامل'},'finish_reason':'length'}]}, {'choices':[{'message':{'content':'تلاتة.'},'finish_reason':'stop'}]}]
        reqs=[bounded_messages([],'إزيك'),bounded_messages([],'اشرحلي الرام')]
        data=b''.join(json.dumps(m).encode()+b'\n' for m in reqs);out=io.StringIO()
        with patch.dict(sys.modules,{'llama_cpp':types.SimpleNamespace(Llama=fake)}),patch.object(sys,'argv',['worker','model.gguf','2','--resident']),patch.object(sys,'stdin',types.SimpleNamespace(buffer=io.BytesIO(data))),redirect_stdout(out):
            self.assertEqual(local_chat_worker.main(),0)
        self.assertEqual([json.loads(x) for x in out.getvalue().splitlines()],['','تلاتة.'])
        self.assertEqual([c.kwargs['max_tokens'] for c in fake.return_value.create_chat_completion.call_args_list],[56,96])
    def test_identity_and_loop(self):
        self.assertIsNone(answer_text('بس بس بس مش عارف','إزيك؟'))
        self.assertIsNone(answer_text('ممكن نتكلم عن ده ممكن نتكلم عن ده','إزيك؟'))
        self.assertNotEqual(answer_text('أهلا يا صديقي، Multi Assistant هنا','إزيك؟'),'أهلا يا صديقي، Multi Assistant هنا')
        self.assertEqual(answer_text('أنا نموذج Qwen','انت موديل ايه؟'),'أنا نموذج Qwen')
    def test_short_speech_is_single_pass(self):
        self.assertEqual(speech_segments('أَهْلًا. أَنَا مَعَاكْ.',conversational=True),('أَهْلًا. أَنَا مَعَاكْ.',))
        self.assertEqual(len(speech_segments('أَهْلًا. أَنَا مَعَاكْ.')),2)
    def test_no_unannounced_conversation_fallback(self):
        s=LocalSpeech(resident=True)
        with patch('multimodal_assistant.spoken_feedback.os.name','nt'),patch.object(LocalSpeech,'neural_configured',True),patch.object(s,'_start_neural',return_value=False),patch.object(s,'_speak_windows_text') as fallback:
            self.assertFalse(s.speak_personalized('أنا معاك',conversational=True));fallback.assert_not_called()
    def test_exact_app_proposal_skips_inference(self):
        self.assertEqual(exact_app_proposal('محتاج برنامج الحاسبة'),'CALCULATOR')
        for text in ('مش محتاج برنامج الحاسبة','محتاج برنامج الحاسبة وبعدين كروم','لو محتاج برنامج الحاسبة','محتاج برنامج الحاسبة؟'):
            self.assertIsNone(exact_app_proposal(text))
        with patch('multimodal_assistant.local_chat.subprocess.Popen') as popen:
            j=ChatJob(None,[],'محتاج برنامج الحاسبة',semantic=True)
            self.assertFalse(j.running);self.assertEqual(j.action_code,'CALCULATOR');popen.assert_not_called()
    def test_polite_launch_not_general_question(self):
        self.assertEqual(canonical_phrase('ممكن تفتحلي الحاسبة؟'),'افتح الحاسبة')
        for text in ('ممكن افتح الحاسبة؟','ازاي افتح الحاسبة؟','ممكن متفتحش الحاسبة؟','ممكن تفتحلي الحاسبة وبعدين كروم؟','ممكن تفتحلي "الحاسبة"؟'):
            self.assertIsNone(canonical_phrase(text),text)

class Routing(unittest.TestCase):
    setUp=base.ChatRouting.setUp;say=base.ChatRouting.say
    def test_permission_and_confirm(self):
        self.c.desktop=DesktopSession(MagicMock(),clock=lambda:self.case.now)
        for text in ('محتاج برنامج الحاسبة','ممكن تفتحلي الحاسبة؟'):
            self.assertEqual(self.say(text).message,'desktop_permission');self.assertIsNone(self.c.chat_request)
        self.c.desktop.enabled=True
        self.assertEqual(self.say('محتاج برنامج الحاسبة').kind,'chat_requested')
        q=self.c.chat_request
        self.assertIsNotNone(self.c.offer_model_action(*q[:3],'CALCULATOR'))
        self.assertIsNone(self.c.desktop.pending)
        self.assertEqual(self.say('نفذ الاقتراح').kind,'staged')
    def test_interruption_retires_proposal_without_disabling_session(self):
        from multimodal_assistant.desktop_app import AssistantDesktopApp
        # Test the real method on a minimal owner-thread fixture.
        self.c.desktop=DesktopSession(MagicMock(),clock=lambda:self.case.now);self.c.desktop.enabled=True
        self.say('محتاج برنامج الحاسبة');q=self.c.chat_request;self.c.offer_model_action(*q[:3],'CALCULATOR')
        f=MagicMock();f.controller=self.c;f._chat_blocks_audio.return_value=True;f._voice_session.state='active'
        old=self.c.chat_epoch
        AssistantDesktopApp._interrupt_conversation(f)
        self.assertEqual(self.c.chat_epoch,old+1);self.assertIsNone(self.c.chat_request);self.assertIsNone(self.c._semantic_action)
        self.assertEqual(self.say('نفذ الاقتراح').kind,'rejected');f._speech.stop.assert_called_once();f._voice_session.renew.assert_called_once()
