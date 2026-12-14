"""Local Kemetone text validation and bounded PCM generation.

No third-party import or model load occurs until the owner-approved engine is
constructed in its isolated environment. The runtime never downloads assets.
"""
import unicodedata
import os
from pathlib import Path
import sys
import tempfile


def load_component(module, raw, torch):
    # Normalize only recognized DDP and weight-normalization key names.
    target = module.state_dict()
    state = {}
    for raw_key, value in raw.items():
        key = raw_key.removeprefix('module.')
        candidates = [key]
        for old, new in (('weight_g', 'parametrizations.weight.original0'),
                         ('weight_v', 'parametrizations.weight.original1')):
            if key == old or key.endswith('.' + old):
                candidates.append(key[:-len(old)] + new)
            if key == new or key.endswith('.' + new):
                candidates.append(key[:-len(new)] + old)
        key = next((k for k in candidates if k in target), key)
        if key in state:
            raise RuntimeError('Duplicate checkpoint key: ' + key)
        state[key] = value
    # Legacy AdaIN uses parameter-free instance normalization. Recreate only
    # exact missing weight/bias pairs in those layers; do not invent weights.
    restored = []
    for name, layer in list(module.named_modules()):
        if layer.__class__.__name__ != 'AdaIN1d':
            continue
        norm = layer.norm
        if not isinstance(norm, torch.nn.InstanceNorm1d) or not norm.affine or norm.track_running_stats:
            continue
        prefix = name + '.norm.' if name else 'norm.'
        if prefix+'weight' not in state and prefix+'bias' not in state:
            layer.norm = torch.nn.InstanceNorm1d(norm.num_features, eps=norm.eps,
                                                  momentum=norm.momentum, affine=False,
                                                  track_running_stats=False)
            restored.append(name)
    module.load_state_dict(state, strict=True)
    return len(state), len(restored)


def strict_model(root, torch, KModel):
    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp)/"empty.pth"
        torch.save({}, empty)
        model = KModel(repo_id="Rabe3/kemetone", config=str(root/"config.json"), model=str(empty))
    checkpoint = torch.load(root/"kemetone.pth", map_location="cpu", weights_only=True)
    expected = {name for name, _ in model.named_children()}
    if set(checkpoint) != expected:
        raise RuntimeError("Kemetone checkpoint component mismatch")
    for name in sorted(expected):
        load_component(getattr(model, name), checkpoint[name], torch)
    return model.eval()



def valid_arabic_text(text):
    if not isinstance(text, str) or not 1 <= len(text) <= 180 or text != text.strip():
        return False
    if not any(0x600 <= ord(c) <= 0x6ff and unicodedata.category(c).startswith('L') for c in text):
        return False
    return all(c in ' ،؛؟.!' or (0x600 <= ord(c) <= 0x6ff and unicodedata.category(c)[0] in 'LM') for c in text)


# The display keeps the original answer. Only speech gets normalized; never
# interpret this text as an action. Spell unknown Latin terms for audibility.
_DIGITS = ('صفر','واحد','اتنين','تلاتة','أربعة','خمسة','ستة','سبعة','تمانية','تسعة')
_TEENS=('عشرة','حداشر','اتناشر','تلتاشر','اربعتاشر','خمستاشر','ستاشر','سبعتاشر','تمنتاشر','تسعتاشر')
_TENS=('','','عشرين','تلاتين','أربعين','خمسين','ستين','سبعين','تمانين','تسعين')
_HUNDREDS=('','مية','ميتين','تلتمية','أربعمية','خمسمية','ستمية','سبعمية','تمنمية','تسعمية')


def _read_integer(value):
    digits=''.join(str(unicodedata.decimal(c)) for c in value)
    if len(digits)>4 or (len(digits)>1 and digits[0]=='0'):
        return ' '.join(_DIGITS[int(c)] for c in digits)
    def cardinal(n):
        if n<10: return _DIGITS[n]
        if n<20: return _TEENS[n-10]
        if n<100:
            a,b=divmod(n,10)
            return (_DIGITS[b]+' و' if b else '')+_TENS[a]
        if n<1000:
            a,b=divmod(n,100)
            return _HUNDREDS[a]+(' و'+cardinal(b) if b else '')
        a,b=divmod(n,1000)
        prefix='ألف' if a==1 else 'ألفين' if a==2 else _DIGITS[a]+' آلاف'
        return prefix+(' و'+cardinal(b) if b else '')
    return cardinal(int(digits))


_LETTERS = dict(zip('abcdefghijklmnopqrstuvwxyz', ('إيه','بي','سي','دي','إي','إف','جي','إتش','آي','جاي','كي','إل','إم','إن','أو','بي','كيو','آر','إس','تي','يو','في','دبليو','إكس','واي','زد')))
_TERMS = {'cpu':'سي بي يو','gpu':'جي بي يو','ram':'رام','windows':'ويندوز','qwen':'كوين','python':'بايثون','ssd':'إس إس دي','gb':'جيجا بايت','mb':'ميجا بايت','ai':'ذكاء اصطناعي','usb':'يو إس بي','wifi':'واي فاي','pc':'بي سي','notepad':'نوت باد'}


def speech_segments(text, *, conversational=False):
    import re
    if not isinstance(text,str) or not 1<=len(text)<=640:
        raise ValueError('Arabic speech text required')
    has_arabic=any(0x600<=ord(c)<=0x6ff and unicodedata.category(c).startswith('L') for c in text)
    numeric_only=bool(re.fullmatch(r'[\d\s+%=.,٫٪/\-]+',text) and any(c.isdecimal() for c in text))
    if not has_arabic and not numeric_only:raise ValueError('Arabic or numeric speech text required')
    if any(unicodedata.category(c).startswith('C') and c not in '\n\t' for c in text):
        raise ValueError('unsupported control character')
    def number(match):
        return _read_integer(match.group())
    text=re.sub(r'(?<=\d)[.٫](?=\d)', ' فاصلة ',text)
    text=re.sub(r'\d+',number,text)
    text=re.sub(r'[A-Za-z]+',lambda m:_TERMS.get(m.group().lower()) or ' '.join(_LETTERS[c] for c in m.group().lower()),text)
    for old,new in (('%',' في المية '), ('٪',' في المية '), ('+',' زائد '), ('=',' يساوي '), ('/',' على '), ('-',' ناقص '), ('@',' آت '), (':','،'), (';', '؛'), (',','،'), ('?','؟')):
        text=text.replace(old,new)
    text=''.join(c if c in ' ،؛؟.!' or (0x600<=ord(c)<=0x6ff and unicodedata.category(c)[0] in 'LM') else ' ' for c in text)
    words=text.split(); result=[]; current=''
    # Keep a short complete spoken turn together. Do not manufacture a pause
    # after every sentence or split a phrase at the old arbitrary 85 chars.
    whole=' '.join(words)
    if conversational and len(whole)<=140 and valid_arabic_text(whole):return (whole,)
    limit=140 if conversational else 85
    for word in words:
        if len(word)>85: raise ValueError('speech word too long')
        candidate=(current+' '+word).strip()
        if len(candidate)>limit:
            if valid_arabic_text(current): result.append(current)
            current=word
        else: current=candidate
        if current.endswith(('.', '؟', '!','؛')) and valid_arabic_text(current):
            result.append(current);current=''
    if current and valid_arabic_text(current): result.append(current)
    if not result or len(result)>20: raise ValueError('speech segmentation limit')
    return tuple(result)


class KemetoneEngine:
    """An explicitly approved local model and its exact phonemizer."""
    def __init__(self, model_dir):
        root = Path(model_dir).resolve(strict=True)
        for file in ('config.json','kemetone.pth','voices/kemetone.pt','kemetone/__init__.py'):
            p = root/file
            if not p.is_file() or p.stat().st_size <= 0:
                raise FileNotFoundError('missing approved local asset: '+file)
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        import torch
        from .runtime_metrics import voice_cpu_threads
        torch.set_num_threads(voice_cpu_threads())
        import numpy as np
        # Keep the native DLL search handle alive for the engine lifetime.
        import espeakng_loader as espeak
        lib = Path(espeak.get_library_path())
        self._dll = os.add_dll_directory(str(lib.parent)) if os.name == "nt" else None
        os.environ["KEMETONE_ESPEAK_LIB"] = str(lib)
        os.environ["ESPEAK_DATA_PATH"] = str(Path(espeak.get_data_path()).parent)
        from kokoro import KModel
        sys.path.insert(0,str(root))
        try:
            from kemetone import EgyptianG2P
            self.model=strict_model(root, torch, KModel)
            self.voice=torch.load(str(root/'voices/kemetone.pt'),map_location='cpu',weights_only=True)
            self.g2p=EgyptianG2P()
            self.torch,self.np=torch,np
        finally:
            sys.path.remove(str(root))

    def synthesize(self, text, *, pronunciation_aid=True):
        if not valid_arabic_text(text):
            raise ValueError('bounded Arabic-only text required')
        from .egyptian_vowels import assist
        # Preserve letters and existing model-supplied vowels; add only known missing marks.
        ipa=self.g2p(assist(text) if pronunciation_aid else text)
        context = getattr(self.model, "context_length", 512)
        if type(context) is not int: context = 512
        if not isinstance(ipa,str) or not 0 < len(ipa) <= min(510,len(self.voice),context-2):
            raise ValueError('invalid phoneme sequence length')
        with self.torch.inference_mode():
            audio=self.model(ipa,self.voice[len(ipa)-1]).detach().cpu().numpy().reshape(-1)
        np=self.np
        if not 0 < len(audio) <= 480000 or not np.isfinite(audio).all():
            raise ValueError('invalid generated audio')
        pcm=(np.clip(audio,-1,1)*32767).astype('<i2')
        if np.count_nonzero(np.abs(pcm.astype('int32'))>=32) < max(2,len(pcm)//100):
            raise ValueError('generated audio is silent')
        return pcm.tobytes()


def memory_confirmation_text(command):
    """Speak only the canonical action, not the user's private alias."""
    from .voice_memory import COMMANDS
    if command not in COMMANDS:
        return None
    # The fixed connective words have Egyptian diacritics; command names come
    # from the closed allowlist. The owner still judges actual pronunciation.
    text='تِقْصُد '+command+'؟ قُول اِحْفَظ التَّعْبِير أَو إِلْغَاء.'
    return text if valid_arabic_text(text) else None
