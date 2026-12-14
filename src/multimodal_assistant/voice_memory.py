"""Explicit, local, bounded personal command aliases; no learned permissions."""
from pathlib import Path
import os
import re
import sqlite3
import threading
import unicodedata
from .text_command_parser import EgyptianTextCommandParser

# Only non-destructive, existing commands. No confirmation, stop, wake or shell aliases.
COMMANDS = ("اطلع فوق", "انزل تحت", "كبر", "صغر", "الصفحة التالية", "الصفحة السابقة",
            "افتح المفكرة", "افتح الحاسبة", "افتح الملفات", "افتح كروم", "افتح ايدج", "افتح باوربوينت", "افتح في ال سي")
BUILTIN = {"انزل تحت شوية": "انزل تحت", "انزل شوية": "انزل تحت", "اعمل سكرول لتحت": "انزل تحت",
           "اطلع فوق شوية": "اطلع فوق", "اطلع لفوق": "اطلع فوق", "اعمل سكرول لفوق": "اطلع فوق",
           "كبر شوية": "كبر", "صغر شوية": "صغر"}

def normalized(text):
    if not isinstance(text, str) or not 1 <= len(text) <= 64:
        return None
    value = EgyptianTextCommandParser._normalize(text)
    return value.casefold() if value and len(value.casefold()) <= 64 else None

def fact_key(text):
    if not isinstance(text,str) or not 1<=len(text)<=48:
        return None
    value=EgyptianTextCommandParser._normalize(text)
    if not value or len(value)>48 or not all(c==' ' or c.isalnum() for c in value):
        return None
    return value.casefold()


def fact_value(text):
    if not isinstance(text,str) or not 1<=len(text)<=160 or not text.strip():
        return None
    if any(unicodedata.category(c).startswith('C') for c in text):
        return None
    return text.strip()


def fact_request(text):
    """Explicit statement or retrieval. Values are data, never command aliases."""
    if not isinstance(text,str) or not 1<=len(text)<=240 or any(unicodedata.category(c).startswith('C') for c in text):
        return None
    text=' '.join(text.split())
    match=re.fullmatch(r'(?:افتكر|افتكري|تذكر) (?:ان|إن|أن) (.+?) (?:هو|هي|=) (.+)',text)
    if match:
        key,val=fact_key(match[1]),fact_value(match[2])
        return ('save',key,val) if key and val else None
    # Natural but literal, consent-based preferences with a shared key namespace.
    labels={
        'اللون المفضل':('لوني المفضل','اللون اللي بحبه','اللون المفضل عندي','اللون المفضل'),
        'المشروب المفضل':('مشروبي المفضل','المشروب اللي بحبه','المشروب المفضل عندي','المشروب المفضل'),
        'الاكل المفضل':('أكلتي المفضلة','اكلتي المفضلة','الأكل اللي بحبه','الاكل اللي بحبه','الأكل المفضل','الاكل المفضل','الأكل المفضل عندي'),
        'الهواية':('هوايتي','هوايتي المفضلة','الهواية المفضلة'),
        'اللغة المفضلة':('لغتي المفضلة','اللغة اللي بفضلها','اللغة المفضلة'),
        'الفريق المفضل':('فريقي المفضل','الفريق اللي بشجعه','الفريق المفضل'),
    }
    aliases={fact_key(alias):key for key,forms in labels.items() for alias in forms}
    norm=EgyptianTextCommandParser._normalize(text)
    if norm is not None:
        query=re.fullmatch(r'(?:فاكر|فاكرة|ايه|فكرني ب|فكريني ب|استرجع|استرجعي) ?(.+?)',norm.rstrip('؟?').rstrip())
        if query:
            key=fact_key(query[1])
            if key in aliases:return ('recall',aliases[key],None)
            if key and norm.startswith(('فاكر ','فاكرة ')):return ('recall',key,None)
        for key,forms in labels.items():
            for alias in sorted(forms,key=len,reverse=True):
                if not text.startswith(alias+' '):continue
                val=text[len(alias)+1:]
                for prefix in ('هو ','هي ','بقى '):
                    if val.startswith(prefix):val=val[len(prefix):];break
                value=fact_value(val)
                n=EgyptianTextCommandParser._normalize(val)
                if (value and n and len(value.split())<=8 and all(c==' ' or c.isalpha() for c in value)
                    and not set(n.split()) & {'ايه','مين','امتى','ليه','مش','لا','ما','بلاش','لو','او','ثم','وبعدين'}):
                    return ('save',key,value)
                return None
    match=re.fullmatch(r'(?:أنا|انا) (?:بحب|بفضل) (?:اللون )?(.+)',text)
    if match and re.fullmatch(r'(?:ال)?(?:ازرق|أزرق|احمر|أحمر|اخضر|أخضر|اصفر|أصفر|ابيض|أبيض|اسود|أسود|بنفسجي|وردي|برتقالي|رمادي|بني)',match[1]):
        return ('save','اللون المفضل',match[1])
    match=re.fullmatch(r'(?:استرجع|استرجعي|فكرني ب|فكريني ب) (.+)',text)
    if match:
        key=fact_key(match[1]);key=aliases.get(key,key)
        return ('recall',key,None) if key else None
    return None


def safe_alias(text):
    from .desktop_control import PHRASES, APP_WORDS
    value = normalized(text)
    if not value or value in {"افتح", "افتح برنامج", "شغل برنامج", "انتقل", "القائمة", "افتح القائمة", "palette", "ارجع للاستعداد", "وضع الاستعداد", "one", "two", "اختار الاول", "اختار التاني", "الاولى", "الثانية", "التانية"} or value in PHRASES or value in EgyptianTextCommandParser._INTENTS or value in BUILTIN or value in {normalized(word) for words in APP_WORDS.values() for word in words}:
        return None
    from .personality import preference_request, social_reply
    from .local_chat import question
    if (preference_request(value) is not None or social_reply(value) is not None
            or fact_request(value) is not None or question(value) is not None
            or value.split()[0] in ('افتكر','افتكري','تذكر','استرجع','استرجعي','اسال','سؤال','احكيلي')):
        return None
    from .natural_intent import canonical_phrase, needs_scroll_direction
    if needs_scroll_direction(value) or canonical_phrase(value) is not None or value.startswith(("قصدي ", "اقصد ", "كنت اقصد ")) or value in ("قصدي", "اقصد", "كنت اقصد"):
        return None
    if not all(c == ' ' or unicodedata.category(c).startswith('L') for c in value):
        return None
    tokens = set(value.split())
    if tokens & {"لا", "مش", "ما", "مت", "بلاش", "الغاء", "الغي", "نام", "هيفو", "ايوه", "اه", "نعم", "اكد", "وقف", "اقفل", "احذف", "امسح", "احفظ", "احفظي", "علم", "علمني", "بمعنى", "بمعني", "الاول", "التاني", "الثاني", "cancel", "no", "yes", "confirm", "stop", "delete", "close", "open", "focus", "not", "never", "dont", "without", "رفض", "متعملش", "ممنوع", "لن", "لم", "ليس", "ليست", "لست", "بدون", "دون", "غير"}:
        return None
    if any(w.startswith(('مات','مت')) or w.endswith('ش') for w in tokens):
        return None
    return value

def conflicts_with_wake(phrase, name):
    """Reserve the entire vocative namespace, not just the exact wake phrase."""
    key = normalized(name)
    return bool(key and (phrase == key or phrase == 'يا '+key or phrase.startswith('يا '+key+' ')))

class VoiceMemory:
    LIMIT = 1000
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._cache = {}
        if self.path.is_file():
            with self._connect() as db:
                # A previously interrupted first creation may leave an empty DB.
                self._ensure_schema(db)
                rows = db.execute('SELECT phrase, command FROM aliases ORDER BY phrase LIMIT ?', (self.LIMIT,)).fetchall()
            self._cache = {p:c for p,c in rows if safe_alias(p)==p and c in COMMANDS}

    @staticmethod
    def _ensure_schema(db):
        db.execute('CREATE TABLE IF NOT EXISTS aliases (phrase TEXT PRIMARY KEY, command TEXT NOT NULL)')

    def _connect(self):
        # sqlite connection context does not close the connection; wrapper below does.
        from contextlib import contextmanager
        @contextmanager
        def connection():
            db = sqlite3.connect(self.path, timeout=.1)
            try:
                with db:
                    # Do not leave deleted alias text in ordinary SQLite free pages.
                    # This does not erase backups, OS caches or disk remnants.
                    db.execute("PRAGMA secure_delete=ON")
                    yield db
            finally:
                db.close()
        return connection()

    def personality(self):
        from .personality import DEFAULT, Personality
        with self._lock:
            if not self.path.is_file(): return DEFAULT
            with self._connect() as db:
                if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='personality'").fetchone():
                    return DEFAULT
                row = db.execute('SELECT name,address,greeting FROM personality WHERE id=1').fetchone()
            return DEFAULT if row is None else Personality(*row)

    def save_personality(self, request, *, confirmed=False):
        from .personality import DEFAULT, Personality, updated
        if confirmed is not True: raise ValueError('explicit local preference required')
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                db.execute('BEGIN IMMEDIATE')
                self._ensure_schema(db)
                db.execute('CREATE TABLE IF NOT EXISTS personality (id INTEGER PRIMARY KEY CHECK(id=1), name TEXT NOT NULL, address TEXT NOT NULL, greeting TEXT NOT NULL)')
                row = db.execute('SELECT name,address,greeting FROM personality WHERE id=1').fetchone()
                profile = updated(DEFAULT if row is None or request[0] in ('reset','replace') else Personality(*row), request)
                name = normalized(profile.name)
                prefix = 'يا '+name+' '
                if db.execute('SELECT 1 FROM aliases WHERE phrase IN (?,?) OR substr(phrase,1,?)=?', (name, 'يا '+name, len(prefix), prefix)).fetchone():
                    raise ValueError('wake name conflicts with an existing learned expression')
                db.execute('INSERT INTO personality VALUES (1,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name,address=excluded.address,greeting=excluded.greeting', (profile.name,profile.address,profile.greeting))
            return profile

    FACT_LIMIT=100

    def save_fact(self, key, value, *, confirmed=False):
        key,value=fact_key(key),fact_value(value)
        if confirmed is not True or key is None or value is None:
            raise ValueError('explicit fact consent and bounded key/value required')
        with self._lock:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            with self._connect() as db:
                db.execute('BEGIN IMMEDIATE')
                self._ensure_schema(db)
                db.execute('CREATE TABLE IF NOT EXISTS facts (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
                if (db.execute('SELECT 1 FROM facts WHERE name=?',(key,)).fetchone() is None and
                        db.execute('SELECT COUNT(*) FROM facts').fetchone()[0]>=self.FACT_LIMIT):
                    raise ValueError('personal fact limit reached')
                db.execute('INSERT INTO facts VALUES (?,?) ON CONFLICT(name) DO UPDATE SET value=excluded.value',(key,value))
        return value

    def fact_entries(self):
        with self._lock:
            if not self.path.is_file(): return ()
            with self._connect() as db:
                if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facts'").fetchone(): return ()
                rows=db.execute('SELECT name,value FROM facts ORDER BY name LIMIT ?',(self.FACT_LIMIT,)).fetchall()
            return tuple((k,v) for k,v in rows if isinstance(k,str) and isinstance(v,str) and fact_key(k)==k and fact_value(v)==v)

    def recall_fact(self,key):
        key=fact_key(key)
        if key is None: return None
        # Never use stale cache or reinterpret a value as an action.
        return dict(self.fact_entries()).get(key)

    def delete_fact(self,key,*,confirmed=False):
        key=fact_key(key)
        if confirmed is not True or key is None: raise ValueError('explicit deletion required')
        with self._lock:
            if not self.path.is_file(): return
            with self._connect() as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facts'").fetchone():
                    db.execute('DELETE FROM facts WHERE name=?',(key,))

    def clear_facts(self,*,confirmed=False):
        if confirmed is not True: raise ValueError('explicit deletion required')
        with self._lock:
            if not self.path.is_file(): return
            with self._connect() as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facts'").fetchone(): db.execute('DELETE FROM facts')

    def resolve(self, text):
        value = normalized(text)
        if value is None:
            return text
        if value in BUILTIN:
            return BUILTIN[value]
        if safe_alias(value) != value:
            return text
        # The durable store is authoritative for personal aliases: a second
        # instance may have deleted or changed one. Never execute stale cache.
        with self._lock:
            if not self.path.is_file():
                self._cache.clear()
                return text
            try:
                with self._connect() as db:
                    row = db.execute('SELECT command FROM aliases WHERE phrase=?', (value,)).fetchone()
                    if row and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='personality'").fetchone():
                        profile = db.execute('SELECT name FROM personality WHERE id=1').fetchone()
                        if profile is not None and conflicts_with_wake(value, profile[0]):
                            row = None
            except sqlite3.Error:
                # Fail closed for learned commands; built-in routing still works.
                self._cache.clear()
                return text
            if row and row[0] in COMMANDS and safe_alias(value) == value:
                if len(self._cache) >= self.LIMIT and value not in self._cache:
                    self._cache.clear()
                self._cache[value] = row[0]
                return row[0]
            self._cache.pop(value, None)
            return text

    def entries(self):
        with self._lock:
            if not self.path.is_file():
                self._cache.clear()
            else:
                with self._connect() as db:
                    rows = db.execute('SELECT phrase, command FROM aliases ORDER BY phrase LIMIT ?', (self.LIMIT,)).fetchall()
                self._cache = {p:c for p,c in rows if safe_alias(p)==p and c in COMMANDS}
            return sorted(self._cache.items())

    def save(self, phrase, command, *, confirmed=False):
        key = safe_alias(phrase)
        if confirmed is not True or key is None or command not in COMMANDS:
            raise ValueError('Choose an explicit, non-conflicting phrase and a supported command.')
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                db.execute('BEGIN IMMEDIATE')
                self._ensure_schema(db)
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='personality'").fetchone():
                    row = db.execute('SELECT name FROM personality WHERE id=1').fetchone()
                    if row is not None and conflicts_with_wake(key, row[0]):
                        raise ValueError('expression conflicts with configured wake name')
                if (db.execute('SELECT 1 FROM aliases WHERE phrase=?', (key,)).fetchone() is None
                        and db.execute('SELECT COUNT(*) FROM aliases').fetchone()[0] >= self.LIMIT):
                    raise ValueError('Memory limit reached.')
                db.execute('INSERT INTO aliases VALUES (?, ?) ON CONFLICT(phrase) DO UPDATE SET command=excluded.command', (key, command))
            self._cache[key] = command

    def delete(self, phrase):
        key = normalized(phrase)
        with self._lock:
            if key is None or not self.path.is_file():
                return
            with self._connect() as db:
                self._ensure_schema(db)
                db.execute('DELETE FROM aliases WHERE phrase=?', (key,))
            self._cache.pop(key, None)

    def clear(self):
        with self._lock:
            if self.path.is_file():
                with self._connect() as db:
                    self._ensure_schema(db)
                    db.execute('DELETE FROM aliases')
            self._cache.clear()


def local_memory_path():
    return Path(os.environ.get('LOCALAPPDATA') or Path.home()/'.local/share')/'Hivo'/'voice-memory.sqlite3'


def parse_teaching_request(text):
    """Explicit teaching grammar. Never interpret arbitrary speech as consent.

    Return a normalized alias and an existing safe canonical command, or None.
    """
    value = normalized(text)
    if value is None or not value.startswith("احفظ "):
        return None
    body = value[len("احفظ "):]
    parts = body.replace(" بمعني ", " بمعنى ").split(" بمعنى ")
    if len(parts) != 2:
        return None
    alias = safe_alias(parts[0])
    canonical = {normalized(c): c for c in COMMANDS}.get(parts[1])
    if alias is None or canonical is None:
        return None
    return alias, canonical
