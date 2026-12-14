"""Small deterministic Egyptian pronunciation aid, not a general diacritizer.
Existing explicit marks are preserved. Ambiguous words are left for the G2P.
"""
import re
import unicodedata

def bare(value):return ''.join(c for c in value if unicodedata.category(c)!='Mn')

WORDS={bare(word):word for word in (
    'النَّهَارْدَه','إِزَّيَّك','إِزَّاي','دِلْوَقْتِي','عَشَان','كِدَه','أَوِي','مَعَاكْ','مَعَاكِي',
    'مَعْلِشْ','مِشْ','لِسَّه','شُوَيَّه','مُمْكِن','مَفْهُوم','مِصْرِي','هَنِعْمِل','هَنَشُوف','حَاجَة','حَاجَات',
    'الْحَاسْبَة','الْمُفَكِّرَة','أَهْلًا','تَمَام','خَلَاص','يَلَّا','أَيُوَه','أَيُوه','عِنْدَك','خُدْ','بُصّ')}

def assist(text):
    def word(match):
        raw=match.group();plain=bare(raw)
        if raw!=plain:return raw
        replacement=WORDS.get(plain,raw)
        return replacement if bare(replacement)==raw else raw
    return re.sub(r'[\u0621-\u064a\u064b-\u065f]+',word,text)
