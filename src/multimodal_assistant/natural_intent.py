"""Bounded Egyptian command grammar, separate from the strict low-level parser.

Only whole utterances matching an explicit action/slot grammar are canonicalized.
No fuzzy matching, substring actions, shell, confirmations or learned permissions.
"""
import re
from .text_command_parser import EgyptianTextCommandParser

_PREFIX = r'(?:(?:ممكن|لو سمحت|من فضلك|يا ريت|ياريت|عايزك|عايز|عاوزك|عاوز|محتاجك) )?'
_SUFFIX = r'(?: (?:شوية|شويه|حبة|حبه|حبتين|سنة|سنه|لو سمحت|من فضلك))?'
_RULES = tuple((re.compile(_PREFIX + pattern + _SUFFIX), canonical) for pattern, canonical in (
    (r'(?:انزل|نزللي|نزلي|حرك|حركلي|حرك لي)(?: (?:الصفحة|الصفحه|الشاشة|الشاشه))? (?:لتحت|للاسفل|ناحية تحت|تحت)', 'انزل تحت'),
    (r'(?:اطلع|طلعلي|طلعي|حرك|حركلي|حرك لي)(?: (?:الصفحة|الصفحه|الشاشة|الشاشه))? (?:لفوق|للاعلى|ناحية فوق|فوق)', 'اطلع فوق'),
    (r'(?:اعمل|اعملي|اعمللي|سوي) (?:سكرول|اسكرول|scroll) (?:لتحت|تحت|للاسفل|down)', 'انزل تحت'),
    (r'(?:انزل|نزل|نزلي|نزللي) (?:كمان|شوية كمان|شويه كمان|لتحت كمان|تحت كمان)', 'انزل تحت'),
    (r'(?:اطلع|طلع|طلعي|طلعلي) (?:كمان|شوية كمان|شويه كمان|لفوق كمان|فوق كمان)', 'اطلع فوق'),
    (r'(?:رجعني|ارجعني|ارجع) (?:للصفحة|للصفحه|للسلايد|للشريحة|للشريحه) (?:اللي فاتت|اللي فات|اللي كنت فيها|اللي قبلها)', 'الصفحة السابقة'),
    (r'(?:قرب|قربي|قربلي|زود) (?:الزوم|التكبير)', 'كبر'),
    (r'(?:بعد|بعدي|بعدلي|قلل) (?:الزوم|التكبير)', 'صغر'),
    (r'(?:اعمل|اعملي|اعمللي|سوي) (?:سكرول|اسكرول|scroll) (?:لفوق|فوق|للاعلى|up)', 'اطلع فوق'),
    (r'(?:كبرلي|كبر لي|كبر|زود حجم) (?:الصفحة|الصفحه|العرض|الخط|الصورة|الصوره)', 'كبر'),
    (r'(?:صغرلي|صغر لي|صغر|قلل حجم) (?:الصفحة|الصفحه|العرض|الخط|الصورة|الصوره)', 'صغر'),
    (r'(?:اعمل|اعملي|اعمللي) (?:زوم|zoom) (?:ان|داخل|in)', 'كبر'),
    (r'(?:اعمل|اعملي|اعمللي) (?:زوم|zoom) (?:اوت|خارج|out)', 'صغر'),
    (r'(?:روح|وديني|انقلني|انتقل) (?:للصفحة|للصفحه|للسلايد|للشريحة|للشريحه) (?:اللي بعدها|اللي بعده|اللي بعد كده|التالية|التانيه)', 'الصفحة التالية'),
    (r'(?:روح|وديني|انقلني|انتقل) (?:للصفحة|للصفحه|للسلايد|للشريحة|للشريحه) (?:اللي قبلها|اللي قبله|اللي قبل كده|السابقة|السابقه)', 'الصفحة السابقة'),
))


def canonical_phrase(text):
    """Return a supported canonical phrase or None; no ambiguous guesses."""
    if not isinstance(text, str) or not 0 < len(text) <= 64:
        return None
    phrase = EgyptianTextCommandParser._normalize(text)
    if not phrase:
        return None
    phrase = phrase.casefold()
    # Questions, negatives, multi-actions, punctuation and extra text cannot
    # match these full-utterance grammars. Do not remove such content.
    for pattern, canonical in _RULES:
        if pattern.fullmatch(phrase):
            return canonical
    # App resolution is still restricted to the existing closed registry.
    from .desktop_control import APP_WORDS
    # A terminal question mark in a polite *explicit launch* is a request,
    # not permission to guess an action. Other questions remain read-only.
    if phrase.endswith(('؟','?')) and re.match(r'^(?:ممكن|لو سمحت|من فضلك) (?:تفتح|تجيب|تشغل)',phrase):
        phrase=phrase[:-1].rstrip()
    match = re.fullmatch(_PREFIX + r'(?:افتحلي|افتح لي|افتح|شغلي|شغل لي|شغل|جيبلي|جيب لي|تجيبلي|تجيب لي|تجيب|هاتلي|هات لي|تفتحلي|تفتح لي|تفتح) (?:برنامج )?(.+)' + r'(?: (?:لو سمحت|من فضلك))?', phrase)
    if match:
        target = match.group(1)
        for suffix in (' لو سمحت',' من فضلك'):
            if target.endswith(suffix): target = target[:-len(suffix)]
        for words in APP_WORDS.values():
            if target in {EgyptianTextCommandParser._normalize(word).casefold() for word in words}:
                return 'افتح ' + target
    return None


def needs_scroll_direction(text):
    """A directionless scroll is a question, never a default movement."""
    if not isinstance(text, str) or not 0 < len(text) <= 64:
        return False
    phrase = EgyptianTextCommandParser._normalize(text)
    return phrase is not None and re.fullmatch(
        _PREFIX + r'(?:(?:اعمل|اعملي|اعمللي) )?(?:سكرول|اسكرول|scroll)' + _SUFFIX,
        phrase.casefold()) is not None


def scroll_direction_reply(text):
    if not isinstance(text, str) or len(text) > 64:
        return None
    phrase = EgyptianTextCommandParser._normalize(text)
    return {"فوق":"اطلع فوق", "لفوق":"اطلع فوق", "للاعلى":"اطلع فوق", "اطلع فوق":"اطلع فوق",
            "تحت":"انزل تحت", "لتحت":"انزل تحت", "للاسفل":"انزل تحت", "انزل تحت":"انزل تحت"}.get(phrase)


def requested_app_name(text):
    """Full launch request; returned name is not a path or authorization."""
    if not isinstance(text,str) or not 0<len(text)<=64:return None
    phrase=EgyptianTextCommandParser._normalize(text)
    if not phrase:return None
    match=re.fullmatch(_PREFIX+r'(?:افتحلي|افتح لي|افتح|شغلي|شغل لي|شغل|open) (.+)',phrase.casefold())
    if not match:return None
    name=match.group(1)
    for suffix in (' لو سمحت',' من فضلك'):
        if name.endswith(suffix):name=name[:-len(suffix)]
    from .approved_apps import normalized_name
    return normalized_name(name)
