"""Optional, local, read-only language inference. No model output enters a router.

A bounded resident child can reuse the loaded model between questions. All
conversation history is bounded, volatile, and never written to SQLite.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import threading
import time
import unicodedata
from dataclasses import dataclass

from .runtime_metrics import memory, voice_cpu_threads
from .voice_memory import COMMANDS, fact_key, fact_value

MAX_QUESTION = 320
MAX_REPLY = 320
GIB = 1024**3
SYSTEM = ("إنت مساعد شخصي محلي اسمه Multi Assistant. كلم المستخدم بالمصري القاهري الطبيعي. "
          "جاوب آخر كلامه مباشرة، بجملة قصيرة مفيدة؛ لو طلب شرح زوّد التفاصيل. "
          "ما تعيدش التحية أو اسمك كل مرة. لو الكلام مش واضح اسأل سؤال محدد. "
          "المضيف مسؤول عن الأوامر المسموحة بإذن المستخدم؛ ما تنفذش بنفسك وما تدعيش تنفيذ أو عدم قدرة من نفسك. "
          "مفيش إنترنت. اكتب كلام مفهوم يتقال بصوت، من غير رموز أو تكرار. "
          "اكتب التشكيل المصري في الكلمات اللي نطقها ممكن يلتبس، وحافظ على نفس لهجة المستخدم، من غير إعراب الفصحى.")


# The model may suggest only a public, bounded command. Suggestions are
# displayed/spoken as data; the user must issue a new command independently.
SEMANTIC_CODES = dict(zip(('UP','DOWN','ZOOM_IN','ZOOM_OUT','NEXT','PREVIOUS',
    'NOTEPAD','CALCULATOR','FILES','CHROME','EDGE','POWERPOINT','VLC'), COMMANDS))
SEMANTIC_SYSTEM = ('Classify the Egyptian Arabic request into exactly ONE code from: '
    + '; '.join(code+' = '+phrase for code,phrase in SEMANTIC_CODES.items())
    + '. If it is unclear, negative, conditional, quoted, multiple actions, a question, or outside this list, output UNKNOWN. '
      'Examples: محتاجك تنزل الصفحة شوية -> DOWN; عايزك تجيب النوت باد -> NOTEPAD; '
      'ممكن تكبر الكلام -> ZOOM_IN; مش عايزك تفتح كروم -> UNKNOWN; '
      'افتح كروم وبعدين المفكرة -> UNKNOWN. Return only the exact code; do not execute or add text. The application will ask for explicit confirmation if needed.')


def semantic_prompt(text):
    """Opt in via a clear request or a positive request-shaped unknown turn.

    No model inference is needed for known commands; callers check the existing
    router first. Negations/questions never become executable model output.
    """
    text=clean_text(text, MAX_QUESTION)
    if not text or question(text) is not None: return None
    from .text_command_parser import EgyptianTextCommandParser
    norm=EgyptianTextCommandParser._normalize(text)
    if not norm or any(c in text for c in '؟?!;؛\n'): return None
    words=norm.split()
    if any(w in {'لا','مش','ما','بلاش','لو','اذا','ثم','وبعدين','ولا','او','ليس','لن','لم','بدون'} or w.startswith(('متعمل','ماتعمل')) for w in words):
        # 'لو سمحت' is polite; remove only that exact prefix before the check.
        if norm.startswith('لو سمحت '):
            norm=norm[len('لو سمحت '):];words=norm.split()
        if any(w in {'لا','مش','ما','بلاش','لو','اذا','ثم','وبعدين','ولا','او','ليس','لن','لم','بدون'} or w.startswith(('متعمل','ماتعمل')) for w in words):return None
    if re.match(r'^(?:فسر طلبي|افهم طلبي)\s+\S',norm):
        return text
    # Ordinary requests such as 'ممكن نتكلم شوية' belong to conversation,
    # not to a closed command classifier. Ambiguous action cues remain
    # suggestions only and cannot directly authorize desktop changes.
    if re.match(r'^(?:عايزك|عاوزك|محتاجك|ممكن|ياريت|يا ريت|من فضلك|ساعدني|خليني)\s+\S',norm):
        if re.search(r'\b(?:تفتح|افتح|تجيب\w*|جيب\w*|تطلع\w*|طلع\w*|تنزل\w*|انزل\w*|تحرك\w*|حرك\w*|تكبر\w*|كبر\w*|تصغر\w*|صغر\w*|تشغل\w*|شغل\w*|تكتب\w*|اكتب\w*|تروح\w*|تدخل\w*|تتنقل\w*|تبدل\w*|سكرول|زوم|تصفح\w*|تفتحلي|تحسب\w*|تعدي\w*|ترجع\w*|ترجعلي|تقدم\w*)\b',norm):
            return text
    if re.match(r'^(?:محتاج|عايز|عاوز) (?:اكتب|احسب|افتح|اشغل|ادخل|اتصفح|اقرا|برنامج)\s+\S',norm):return text
    return None


def target_action_evidence(code,text):
    from .text_command_parser import EgyptianTextCommandParser
    norm=EgyptianTextCommandParser._normalize(text) if isinstance(text,str) else ''
    if not norm:return False
    cues={'UP':r'فوق|لفوق|تطلع|اطلع','DOWN':r'تحت|لتحت|تنزل|انزل','ZOOM_IN':r'تكبر|كبر|تكبير','ZOOM_OUT':r'تصغر|صغر|تصغير',
          'NEXT':r'التالي|بعده|بعد كده|تاليه|التاليه','PREVIOUS':r'السابق|قبله|قبل كده|السابقه'}
    return code in cues and bool(re.search(r'(?<!\w)(?:'+cues[code]+r')(?!\w)',norm))


def exact_app_proposal(text):
    """A named app in a bounded request can skip language inference, not consent."""
    if semantic_prompt(text) is None:return None
    from .desktop_control import APP_WORDS
    from .text_command_parser import EgyptianTextCommandParser
    norm=EgyptianTextCommandParser._normalize(text)
    match=re.fullmatch(r'(?:محتاج|عايز|عاوز) (?:برنامج )?(.+)',norm)
    if match is None:return None
    name=match[1].casefold()
    for app,words in APP_WORDS.items():
        if name in {EgyptianTextCommandParser._normalize(w).casefold() for w in words}:
            return {'notepad':'NOTEPAD','calculator':'CALCULATOR','explorer':'FILES','chrome':'CHROME','edge':'EDGE','powerpoint':'POWERPOINT','vlc':'VLC'}[app]
    return None


# The model can identify a possible explicitly stated non-sensitive preference,
# but cannot write SQLite. The user sees and confirms the exact candidate.
LEARN_KEYS=('اللون المفضل','المشروب المفضل','الاكل المفضل','الهواية','موضوع الاهتمام','اللغة المفضلة','نوع الموسيقى المفضل','الفريق المفضل')
LEARN_SYSTEM=('Read only the current Egyptian Arabic statement. Reply with one JSON object with exactly "reply" and "fact". '
    'reply: concise Egyptian Arabic conversation, max 120 characters. fact: null, or object with exactly "key" and "value". '
    'Only suggest an explicitly stated stable, non-sensitive personal preference. Key must be one of '+', '.join(LEARN_KEYS)+'. '
    'Value must be an exact contiguous literal substring of the user statement. Never infer, extract passwords or execute actions. '
    'If in doubt return fact null. The user must independently consent before saving.')


def learn_prompt(text):
    text=clean_text(text,MAX_QUESTION)
    if not text:return None
    from .text_command_parser import EgyptianTextCommandParser
    norm=EgyptianTextCommandParser._normalize(text)
    if not norm or any(c in text for c in '؟?!;؛'):return None
    if not re.match(r'^(?:انا (?:بحب|بفضل|مهتم ب|مهتمة ب)|بحب|بفضل|هوايتي)\s+\S',norm):return None
    if set(norm.split()) & {'لا','مش','ما','بلاش','لو','اذا','ثم','وبعدين','ولا','او','ليس','لن','لم','بدون'}:return None
    return text


def validate_fact_candidate(candidate,prompt):
    if not isinstance(candidate,dict) or set(candidate)!={'key','value'} or learn_prompt(prompt) is None:return None
    k,v=candidate['key'],candidate['value']
    if not isinstance(k,str) or k not in LEARN_KEYS or fact_key(k)!=k:return None
    if not isinstance(v,str) or len(v)>80 or fact_value(v)!=v or not v:return None
    # Compare literal whitespace-normalized spans; do not accept a partial word.
    normalized=clean_text(prompt,MAX_QUESTION)
    match=re.match(r'^(?:(?:أنا|انا) (?:بحب|بفضل|مهتم ب|مهتمة ب)|بحب|بفضل|هوايتي) (.+)$',normalized)
    if not match or re.search(r'(?<!\w)'+re.escape(v)+r'(?!\w)',match[1]) is None:return None
    if any(c in v for c in ':;؟?!/\\') or len(v.split())>8:return None
    return k,v


def learn_reply(value,prompt):
    if not isinstance(value,str) or len(value)>MAX_REPLY:return None,None
    try: obj=json.loads(value)
    except (ValueError,TypeError):return None,None
    if not isinstance(obj,dict) or set(obj)!={'reply','fact'}:return None,None
    reply=answer_text(obj['reply'])
    if reply is None:return None,None
    return reply,validate_fact_candidate(obj['fact'],prompt)


def semantic_reply(value):
    if not isinstance(value,str):return None
    phrase=SEMANTIC_CODES.get(value.strip())
    if phrase is not None:return 'لو ده قصدك، قول: '+phrase
    if value.strip()=='UNKNOWN':return 'مش متأكدة من قصدك. وضح طلبك من فضلك.'
    return None


def clean_text(value, maximum):
    if not isinstance(value, str) or not 0 < len(value) <= maximum:
        return None
    if any(unicodedata.category(c).startswith('C') and c not in '\n\t' for c in value):
        return None
    value = ' '.join(value.split())
    return value if value else None


def question(text):
    """Only explicit questions or conversation prefixes; never a command fallback."""
    text = clean_text(text, MAX_QUESTION)
    if not text:
        return None
    if text in ('كمل الشرح', 'وضح اكتر', 'وضح أكتر', 'اديني مثال', 'إديني مثال', 'اشرح اكتر', 'اشرح أكتر'):
        return text
    match = re.fullmatch(r'(?:اسأل|اسال|سؤال|احكيلي|احكي لي|كلمني عن|اشرحلي|اشرح لي|قوللي عن|قولي عن)\s+(.+)', text)
    if match:
        return match.group(1)
    if re.match(r'^(?:(?:ممكن|عايزك|عاوزك|محتاجك|ياريت|يا ريت|من فضلك) (?:تقوللي|تقولي|تقول لي|تشرحلي|تشرح لي|تحكيلي|تحكي لي|تحكي|تكلمني|تكلميني|تساعدني أفهم|تفهمني|تفهميني|ترد عليا)|عايز اعرف|عاوز اعرف|عايز أعرف|عاوز أعرف)\s+',text):
        return text
    if re.match(r'^(?:ايه|إيه|ايش|ازاي|إزاي|ليه|لماذا|ما هو|ما هي|ماذا|كيف|هل|مين|امتى|إمتى|what|why|how|who|when|where)\s+', text, re.I):
        return text
    return None


@dataclass(frozen=True)
class ChatConfig:
    interpreter: Path
    model: Path

    @classmethod
    def from_env(cls):
        python = os.environ.get('HIVO_CHAT_PYTHON')
        model = os.environ.get('HIVO_CHAT_MODEL')
        if not python or not model:
            return None
        try:
            p, m = Path(python), Path(model)
            if not p.is_absolute() or not m.is_absolute() or any(str(x).startswith(('\\\\','//')) for x in (p,m)):
                return None
            for path in (p,m):
                if '..' in path.parts:
                    return None
                for part in (path,*path.parents):
                    info=part.lstat()
                    if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&0x400:
                        return None
            p, m = p.resolve(strict=True), m.resolve(strict=True)
            if not p.is_file() or not m.is_file() or m.suffix.lower() != '.gguf':
                return None
            if m.stat().st_size <= 4 or m.stat().st_size > 4*GIB:
                return None
            with m.open('rb') as stream:
                if stream.read(4) != b'GGUF':
                    return None
            return cls(p, m)
        except (OSError, ValueError):
            return None


def admission(model_size, available, system_cpu=None):
    """Conservative CPU-only cold-start budget, not a measured model guarantee."""
    if type(model_size) is not int or not 4 < model_size <= 4*GIB:
        return False
    if type(available) is not int or available < max(3*GIB, model_size*2+GIB):
        return False
    return system_cpu is None or (isinstance(system_cpu, (int, float)) and 0 <= system_cpu <= 80)


def bounded_messages(history, prompt, *, semantic=False, learn=False, personality=None):
    prompt = clean_text(prompt, MAX_QUESTION)
    if prompt is None:
        raise ValueError('invalid question')
    if semantic or learn:
        return [{'role':'system','content':SEMANTIC_SYSTEM if semantic else LEARN_SYSTEM},{'role':'user','content':prompt}]
    system = SYSTEM
    if personality is not None:
        from .personality import Personality
        if isinstance(personality, Personality):
            system += ' اسم النداء بتاعك هو ' + personality.name + '.'
            if personality.address:
                system += ' اللقب اللي المستخدم اختاره: ' + personality.address + '. استخدمه لما يناسب السياق مش في كل رد.'
    messages = [{'role': 'system', 'content': system}]
    for q, a in tuple(history)[-2:]:
        q, a = clean_text(q, MAX_QUESTION), clean_text(a, MAX_REPLY)
        if q and a:
            messages.extend(({'role':'user','content':q}, {'role':'assistant','content':a}))
    messages.append({'role':'user','content':prompt})
    return messages


def completed_reply(value, reason=None, maximum=MAX_REPLY):
    """Never publish a character-cut or token-cut unfinished sentence."""
    if not isinstance(value,str):return None
    value=value.strip()
    if reason=='length' or len(value)>maximum:
        prefix=value[:maximum]
        matches=list(re.finditer(r'[.!؟!؛](?=\s|$)',prefix))
        if not matches:return None
        value=prefix[:matches[-1].end()].strip()
    return clean_text(value,maximum)


def answer_text(value, prompt=None):
    value = clean_text(value, MAX_REPLY)
    if value is None or '<think>' in value.casefold() or '</think>' in value.casefold():
        return None
    if isinstance(prompt,str):
        identity_requested = re.search(r'موديل|نموذج|كوين|qwen|ذكاء اصطناعي|روبوت|بشر|انسان|إنسان|مين انت|مين إنت|انت مين|إنت مين|اسمك|نوعك|حقيقتك|صنعك|طورك|model|who are you',prompt,re.I)
        # Compare without vowel marks, but preserve the original for speech.
        bare=''.join(c for c in value if unicodedata.category(c)!='Mn')
        if not identity_requested and (re.search(r'(?:^|[.!،؟]\s*)(?:(?:أ|ا)نا|إنني|انني|I am|I\x27m|As an)\s+(?:عبارة عن\s+|مجرد\s+|مساعد\s+|برنامج\s+)?(?:موديل|نموذج|model|language model|AI model|artificial intelligence|ذكاء اصطناعي|Qwen|كوين)',bare,re.I)
                or re.search(r'\b(?:Multi Assistant|Qwen)\b',bare,re.I)):
            return None
        words=re.findall(r'[^\W_]+',bare.casefold())
        if any(0x600<=ord(c)<=0x6ff and unicodedata.category(c).startswith('L') for c in prompt) and not any(0x600<=ord(c)<=0x6ff and unicodedata.category(c).startswith('L') for c in bare) and not re.search(r'[0-9٠-٩]',bare):
            return None
        if any(words[i]==words[i+1] and words[i] in {'بس','يعني','تمام'} for i in range(len(words)-1)) or any(words[i]==words[i+1]==words[i+2] for i in range(len(words)-2)):
            return None
        if len(words)>=8 and any(words[i:i+4]==words[i+4:i+8] for i in range(len(words)-7)):
            return None
    return value


def early_sentence(text, prompt):
    if not isinstance(text,str) or len(text)>MAX_REPLY:return None
    for match in re.finditer(r'[.!؟!؛](?=\s)',text):
        end=match.end()
        candidate=text[:end].strip()
        if not 15<=len(candidate)<=140 or len(candidate.split())<3:continue
        if answer_text(candidate,prompt)!=candidate:return None
        return candidate
    return None


class ChatJob:
    """Single, cancelable child; never invokes a shell or interprets output."""
    def __init__(self, config, history, prompt, *, system_cpu=None, timeout=45, semantic=False, learn=False, gpu=None, pool=None, personality=None, stream=False):
        self.process = None
        self.started_at = time.monotonic()
        self.result = None
        self.finished = threading.Event()
        self.cancelled = threading.Event()
        self.error = None
        self.prompt = prompt
        self.semantic = bool(semantic)
        self.learn = bool(learn) and not self.semantic
        self.proposed_fact = None
        self.action_code = None
        self.gpu_requested = False
        self.stream = bool(stream and pool is not None and not self.semantic and not self.learn)
        self._thread = None
        if self.semantic:
            code=exact_app_proposal(prompt)
            if code is not None:
                self.action_code=code
                self.result=semantic_reply(code)
                self.finished.set()
                return
        try:
            if not admission(config.model.stat().st_size, memory()[1], system_cpu):
                raise ValueError('resource-budget')
            payload = json.dumps(bounded_messages(history, prompt, semantic=self.semantic, learn=self.learn, personality=personality), ensure_ascii=False).encode('utf-8')
            worker = Path(__file__).with_name('local_chat_worker.py').resolve()
            env = os.environ.copy()
            from .gpu_budget import gpu_layers
            enabled=os.environ.get('HIVO_CHAT_GPU')=='auto'
            from .gguf_metadata import block_count
            layers=gpu_layers(config.model.stat().st_size,gpu,enabled=enabled,blocks=block_count(config.model) if enabled and gpu is not None else None)
            if enabled and gpu is not None and pool is not None and gpu.free_mib>=512 and gpu.utilization<=80:
                launch=getattr(pool,'idle_launch',lambda:None)()
                if isinstance(launch,tuple) and len(launch)==2:
                    old_args,old_env=launch
                    if old_args[:5]==(str(config.interpreter),'-I',str(worker),str(config.model),str(voice_cpu_threads())) and old_env.get('CUDA_VISIBLE_DEVICES')==gpu.uuid:
                        try:old_layers=int(old_env.get('HIVO_INTERNAL_GPU_LAYERS','0'))
                        except ValueError:old_layers=0
                        if -1<=old_layers<=64 and old_layers!=0:layers=old_layers
            self.gpu_requested=layers != 0
            env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS=str(voice_cpu_threads()), HIVO_INTERNAL_GPU_LAYERS=str(layers))
            # Probe policy only chooses a sole NVIDIA device, identified by UUID.
            if self.gpu_requested: env['CUDA_VISIBLE_DEVICES']=gpu.uuid
            if pool is not None:
                messages=json.loads(payload)
                args=[str(config.interpreter), '-I', str(worker), str(config.model), str(voice_cpu_threads()), '--resident']
                self.process = pool.submit(args, env, {'messages':messages,'stream':True}, timeout, stream=True) if self.stream else pool.submit(args,env,messages,timeout)
                self._thread = threading.Thread(target=self._wait_resident, daemon=True)
                self._thread.start()
                return
            self.process = subprocess.Popen([str(config.interpreter), '-I', str(worker), str(config.model), str(voice_cpu_threads())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self._thread = threading.Thread(target=self._wait, args=(payload,timeout), name='hivo-local-chat', daemon=True)
            self._thread.start()
        except (OSError, ValueError, RuntimeError) as exc:
            self.error = 'resource-budget' if str(exc)=='resource-budget' else 'local-model-start-failed'
            if self.process is not None:
                try:
                    self.process.kill()
                    self.process.communicate(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self.finished.set()

    @property
    def partial(self):
        if not self.stream or self.cancelled.is_set():return None
        value=getattr(self.process,'partial',None)
        return value if isinstance(value,str) and early_sentence(value+' ',self.prompt)==value else None

    @property
    def running(self):
        return not self.finished.is_set()

    def cancel(self):
        self.cancelled.set()
        if self.process is not None and self.process.poll() is None:
            try: self.process.kill()
            except OSError: pass

    def _wait_resident(self):
        try:
            self.process.finished.wait()
            if self.cancelled.is_set(): return
            if self.process.returncode != 0:
                self.error = self.process.error or 'local-model-failed'; return
            value = self.process.value
            if self.learn: self.result,self.proposed_fact=learn_reply(value,self.prompt)
            else:
                self.result=semantic_reply(value) if self.semantic else answer_text(value,self.prompt)
                if self.semantic and self.result and isinstance(value,str):self.action_code=value.strip()
            if self.result is None: self.error='local-model-invalid-reply'
        finally: self.finished.set()

    def _wait(self, payload, timeout):
        try:
            try:
                output, _ = self.process.communicate(payload, timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.communicate()
                self.error='local-model-timeout'
                return
            if self.cancelled.is_set():
                return
            if self.process.returncode != 0 or len(output)>4096:
                self.error='local-model-failed'
                return
            value=json.loads(output.decode('utf-8'))
            if self.learn:self.result,self.proposed_fact=learn_reply(value,self.prompt)
            else:
                self.result=semantic_reply(value) if self.semantic else answer_text(value,self.prompt)
                if self.semantic and self.result and isinstance(value,str):self.action_code=value.strip()
            if self.result is None:
                self.error='local-model-invalid-reply'
        except (OSError, ValueError, UnicodeError):
            self.error='local-model-failed'
        finally:
            self.finished.set()
