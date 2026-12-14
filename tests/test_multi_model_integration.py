import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
from multimodal_assistant.neural_voice import load_component, strict_model
from multimodal_assistant.personality import social_reply
from multimodal_assistant.local_chat import bounded_messages, semantic_reply
from multimodal_assistant.desktop_control import parse_desktop

class DialectTests(unittest.TestCase):
    def test_reported_greeting_and_identity(self):
        for text, key in [('إزيك عامل إيه النهارده؟','hello'),('إنت اسمك إيه؟','identity'),('اسمك إيه','identity')]:
            self.assertEqual(social_reply(text),key)
    def test_no_social_false_action(self):
        for text in ['إزيك وافتح المفكرة','مش اسمك ايه','افتح المفكرة']:
            self.assertIsNone(social_reply(text))
    def test_explorer_alias(self):
        self.assertEqual(parse_desktop('افتح ماي كومبيوتر').name,'open')
        self.assertEqual(parse_desktop('افتح ماي كومبيوتر').value,'explorer')
        self.assertIsNone(parse_desktop('مش افتح ماي كومبيوتر'))
    def test_prompt_keeps_user_input_separate(self):
        m=bounded_messages([], 'إيه الرام؟')
        self.assertEqual(len(m),2);self.assertEqual(m[-1]['content'],'إيه الرام؟')
        self.assertIn('ما تنفذش',m[0]['content'])
        self.assertIsNone(semantic_reply('NOTEPAD\nCHROME'))

class WeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:import torch
        except ImportError:raise unittest.SkipTest('PyTorch only in isolated voice environment')
        cls.torch=torch
    def module(self):
        t=self.torch
        class AdaIN1d(t.nn.Module):
            def __init__(self):
                super().__init__();self.norm=t.nn.InstanceNorm1d(3,affine=True);self.fc=t.nn.Linear(2,6)
        return AdaIN1d()
    def test_legacy_adain_exact_missing_pair(self):
        m=self.module();state={k:v.clone() for k,v in m.state_dict().items() if not k.startswith('norm.')}
        self.assertEqual(load_component(m,state,self.torch),(2,1));self.assertFalse(m.norm.affine)
        self.assertTrue(self.torch.equal(m.fc.weight,state['fc.weight']))
    def test_partial_missing_pair_rejected(self):
        m=self.module();state=m.state_dict();del state['norm.weight']
        with self.assertRaises(RuntimeError):load_component(m,state,self.torch)
    def test_unrelated_missing_or_extra_rejected(self):
        for extra in (False,True):
            m=self.module();state=m.state_dict()
            if extra:state['bogus']=self.torch.ones(1)
            else:del state['fc.bias']
            with self.assertRaises(RuntimeError):load_component(m,state,self.torch)
    def test_weight_norm_rename(self):
        t=self.torch;m=t.nn.utils.parametrizations.weight_norm(t.nn.Linear(2,3));state={k.replace('parametrizations.weight.original0','weight_g').replace('parametrizations.weight.original1','weight_v'):v for k,v in m.state_dict().items()}
        self.assertEqual(load_component(m,state,t),(3,0))
    def test_duplicate_normalized_keys_rejected(self):
        m=self.module();state=m.state_dict();state['module.fc.weight']=state['fc.weight']
        with self.assertRaisesRegex(RuntimeError,'Duplicate'):load_component(m,state,self.torch)
    def test_component_mismatch_rejected(self):
        t=self.torch
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);t.save({'wrong':{}},p/'kemetone.pth')
            with self.assertRaisesRegex(RuntimeError,'component mismatch'):strict_model(p,t,lambda **kw:t.nn.Sequential(t.nn.Linear(2,3)))
