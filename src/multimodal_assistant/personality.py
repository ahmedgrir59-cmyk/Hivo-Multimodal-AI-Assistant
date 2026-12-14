"""Bounded local preferences. Names and greetings are data, never commands."""
from dataclasses import dataclass, replace
import re
import unicodedata
from .text_command_parser import EgyptianTextCommandParser


def arabic_words(text, *, maximum=48, words=4):
    if not isinstance(text, str) or not 1 <= len(text) <= maximum:
        return None
    value = unicodedata.normalize('NFC', text).strip()
    value = ' '.join(value.split(' '))
    if not value or '  ' in value or len(value.split(' ')) > words:
        return None
    if not all(c == ' ' or (0x600 <= ord(c) <= 0x6ff and unicodedata.category(c)[0] in 'LM') for c in value):
        return None
    if not all(any(c != 'ـ' and unicodedata.category(c).startswith('L') for c in word) for word in value.split()):
        return None
    return value


def valid_name(name):
    value = arabic_words(name, maximum=20, words=1)
    if value is None:
        return None
    norm = EgyptianTextCommandParser._normalize(value)
    if len(norm) < 2:
        return None
    if norm == 'هيفو':
        return value
    from .voice_memory import safe_alias
    if safe_alias(norm) != norm or norm in {'يا','سكون','فوق','تحت','لفوق','لتحت','رد','ردي','ناديني','اسمك','سمي','سمى','احفظ','حاضر','تمام','اهلا','مرحبا','سلام','شكرا','شكراً','ازيك','ازاي','مين','ايه','ممكن','معاك'}:
        return None
    return value


@dataclass(frozen=True)
class Personality:
    name: str = 'هيفو'
    address: str = ''
    greeting: str = 'نعم'

    def __post_init__(self):
        if not isinstance(self.name,str) or not isinstance(self.address,str) or not isinstance(self.greeting,str) or valid_name(self.name) != self.name or (self.address and arabic_words(self.address, maximum=32, words=3) != self.address) or arabic_words(self.greeting) != self.greeting:
            raise ValueError('invalid personality preference')
        if self.address and (EgyptianTextCommandParser._normalize(self.address) == 'يا' or EgyptianTextCommandParser._normalize(self.address).startswith('يا ')):
            raise ValueError('store address without vocative prefix')
        # Both UI and voice use one canonical title. Migrate the earlier UI's
        # embedded-title format in memory without deleting the user's data.
        if ' يا ' in self.greeting:
            greeting, embedded = self.greeting.split(' يا ', 1)
            address = self.address or embedded
            if arabic_words(greeting) != greeting or arabic_words(address, maximum=32, words=3) != address or EgyptianTextCommandParser._normalize(address) == 'يا' or EgyptianTextCommandParser._normalize(address).startswith('يا '):
                raise ValueError('invalid greeting title')
            object.__setattr__(self, 'greeting', greeting)
            object.__setattr__(self, 'address', address)

    def reply(self, key, default):
        if key == "identity":
            return "أنا " + self.name + "، مساعدك المحلي للتحكم في الكمبيوتر."
        if key == 'wake':
            # Explicit greeting containing a vocative is already complete.
            return self.greeting + (' يا ' + self.address if self.address and ' يا ' not in self.greeting else '')
        if self.address and key in ('done','sent','failed','sleep','profile_saved','hello','thanks'):
            if key == 'done':
                return 'حاضر يا ' + self.address + '، عملت اللي طلبته.'
            return default.rstrip('.؟!') + ' يا ' + self.address + '.'
        return default


DEFAULT = Personality()


def preference_request(text):
    """Return field/value for explicit complete requests; never infer from chatter."""
    if not isinstance(text,str) or len(text)>64 or any(unicodedata.category(c)[0]=="C" for c in text):
        return None
    # Keep original spelling for speech, normalize only the command prefix.
    raw=' '.join(text.strip().split())
    parts=raw.split(' ')
    for prefix, field in (('غير اسمك الى','name'),('غيري اسمك الى','name'),('اسمك من دلوقتي','name'),('خلي اسمك','name'),('خلي اسمك يبقى','name'),('سمي نفسك','name'),('سمي نفسك باسم','name'),('ناديني','address'),('رد عليا','greeting'),('ردي عليا','greeting'),('خلي ردك','greeting')):
        count=len(prefix.split())
        if EgyptianTextCommandParser._normalize(' '.join(parts[:count])) != prefix:
            continue
        value=' '.join(parts[count:])
        if field=='address' and value.startswith('يا '): value=value[3:]
        # Handle the longer alternate prefixes without a second parser.
        if field=='name' and value.startswith(('يبقى ','باسم ')): value=value.split(' ',1)[1]
        return field, value
    if EgyptianTextCommandParser._normalize(raw) == 'امسح تفضيلات الشخصية':
        return 'reset', ''
    return None


def updated(profile, request):
    field,value=request
    if field=='reset': return DEFAULT
    if field=='replace' and isinstance(value, Personality): return value
    if field not in ('name','address','greeting'): raise ValueError('unknown preference')
    if field=='greeting' and ' يا ' in value:
        greeting,address=value.split(' يا ',1)
        return replace(profile,greeting=greeting,address=address)
    if field=='address' and ' يا ' in profile.greeting:
        return replace(profile,greeting=profile.greeting.split(' يا ',1)[0],address=value)
    return replace(profile, **{field:value})


def social_reply(text):
    """Small no-action local conversation; not an open-domain language model."""
    if not isinstance(text,str) or len(text)>64:return None
    value=EgyptianTextCommandParser._normalize(text)
    if value is not None: value=value.rstrip("؟?!").rstrip()
    return {'ازيك':'hello','ازيك عامل ايه':'hello','ازيك عامله ايه':'hello','ازيك عاملة ايه':'hello','ازيك عامل ايه النهارده':'hello','ازيك عامله ايه النهارده':'hello','ازيك عاملة ايه النهارده':'hello','عامل ايه النهارده':'hello','عامله ايه النهارده':'hello','عاملة ايه النهارده':'hello','عامل ايه':'hello','عاملة ايه':'hello','اهلا':'hello','صباح الخير':'hello','شكرا':'thanks','متشكر':'thanks','تسلم':'thanks','انت مين':'identity','انتي مين':'identity','انت اسمك ايه':'identity','انتي اسمك ايه':'identity','اسمك ايه':'identity'}.get(value)
