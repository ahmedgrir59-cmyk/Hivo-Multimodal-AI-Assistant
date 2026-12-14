"""Prepare fixed local prompts in an isolated, owner-approved Kemetone environment.
Run after acquiring and auditing the official model files and dependencies.
No download, microphone, or playback is initiated by this script.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import wave
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from multimodal_assistant.spoken_feedback import CACHE_VERSION, PROMPTS

DIACRITIZED = {
    'scroll_direction': 'تِقْصُد سِكْرُولْ لِفُوقْ وَلَّا لِتَحْتْ؟',
    'wake': 'نَعَمْ',
    'profile_saved': 'تَمَام، حَفِظْت تَفْضِيلَاتَك.',
    'hello': 'أَهْلًا، مَعَاك. تِحِبّ أَسَاعْدَك فِي إِيه؟',
    'thanks': 'العَفْو، تَحْت أَمْرَك.',
    'identity': 'أَنَا مُسَاعْدَك المَحَلِّي لِلتَّحَكُّم فِي الكُمْبِيُوتَر.',
    'sleep': 'تَمَام، نَادِينِي لَوِ احْتَجْتِنِي.',
    'clarify': 'تِقْصُدِ الاخْتِيَارِ الأَوَّل وَلَّا الاخْتِيَارِ التَّانِي؟',
    'unknown': 'مَفِهِمْتِشِ الأَمْر. مُمْكِن تِقُولُه تَانِي؟',
    'done': 'تَمَام، عَمِلْتِ اللِّي طَلَبْتُه.',
    'failed': 'مَعْلِشّ، مَقْدِرْتِش أَنَفِّذِ الطَّلَب.',
    'desktop_permission': 'أَقْدَر أَفْتَح البَرْنَامِج، بَس فَعَّل التَّحَكُّم فِي وِينْدُوز مِن الإِعْدَادَات الأَوَّل.',
    'chat_failed': 'مَعْلِشّ، الرَّدّ مَا اكْتَمَلْش. جَرَّب تَانِي.',
    'sent': 'أَرْسَلْتِ الأَمْرِ لِلْبَرْنَامِج.',
    'choose_app': 'تِقْصُد أَنْهِي بَرْنَامِج؟ قُولِ اسْمِ الْبَرْنَامِج.',
    'confirm_close': 'أَقْفِلِ النَّافْذَة؟ قُول أَيُوه أَوْ لَأ.',
    'cancelled': 'تَمّ إِلْغَاءُ الاخْتِيَار.',
    'memory_confirm': 'لَوْ دَه الْمَعْنَى اللِّي تِقْصُدُه، قُول اِحْفَظ التَّعْبِير، أَو إِلْغَاء.',
    'memory_saved': 'تَمَام، حَفِظْت التَّعْبِير. تِقْدَر تِسْتَخْدِمُه بَعْد كِدَه.',
    'fact_confirm': 'لَوْ عَايِزْنِي أَفْتِكِرِ الْمَعْلُومَة دِي، قُول اِحْفَظ الْمَعْلُومَة.',
    'fact_saved': 'تَمَام، حَفِظْت الْمَعْلُومَة عِنْدِي.',
    'fact_missing': 'مَلَقِيتْش مَعْلُومَة مَحْفُوظَة بِالاسْم دَه.', 
    'media_toggle': 'مِش قَادِر أَعْرَف حَالَةِ الْفِيدْيُو. لَوْ عَايِز تِبَدِّلِ التَّشْغِيل قُول تَشْغِيل أَوْ إِيقَافِ الْفِيدْيُو.',
    'gesture_confirm': 'افْتَح كَفّ إِيدَك وَبَعْدِين ضُمِّ الصُّبَاعِين لِلتَّأْكِيد.',
}

def serve_speech(engine, playback, stream, output):
    import contextlib,json
    from multimodal_assistant.neural_voice import speech_segments
    while True:
        raw=stream.readline(16385)
        if not raw: return
        if not raw.endswith(b'\n') or len(raw)>16384: return
        try:
            value=json.loads(raw)
            if not isinstance(value,dict) or len(value)!=1: raise ValueError('invalid speech request')
            if 'key' in value: segments=(DIACRITIZED[value['key']],)
            elif 'text' in value: segments=speech_segments(value['text'])
            elif 'conversation' in value: segments=speech_segments(value['conversation'],conversational=True)
            else: raise ValueError('invalid speech request')
            with contextlib.redirect_stdout(sys.stderr):
                if 'conversation' in value:
                    # Read-only speech can start after the first chunk; no
                    # positive completion is sent unless every chunk played.
                    # A single synthesis worker overlaps the next chunk with
                    # playback of the current chunk. Keep order and bound memory
                    # to two chunks; no concurrent calls to the model.
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        pending = executor.submit(engine.synthesize, segments[0])
                        for index in range(len(segments)):
                            pcm = pending.result()
                            if index+1 < len(segments):
                                pending = executor.submit(engine.synthesize, segments[index+1])
                            playback(pcm)
                else:
                    # Confirmations and action-related readback remain atomic.
                    chunks=[engine.synthesize(part) for part in segments]
                    for pcm in chunks: playback(pcm)
            print('true',file=output,flush=True)
        except Exception:
            # Fail closed. Discard the worker; no positive acknowledgement.
            return


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--resident',action='store_true')
    mode.add_argument('--key',choices=tuple(PROMPTS))
    mode.add_argument('--text-stdin',action='store_true',help='generate private in-memory speech; requires --play')
    parser.add_argument('--play',action='store_true',help='explicit local Windows playback')
    args=parser.parse_args()
    if args.text_stdin and not args.play:
        parser.error('dynamic speech requires --play; it is never cached')
    if args.play and not (args.key or args.text_stdin or args.resident):
        parser.error('--play requires a single key or text-stdin')
    if args.play and os.name!='nt':
        parser.error('local playback is Windows-only')
    from multimodal_assistant.neural_voice import KemetoneEngine, valid_arabic_text
    text=None
    if args.text_stdin:
        raw=sys.stdin.buffer.read(721)
        if len(raw)>720: parser.error('text exceeds input limit')
        text=raw.decode('utf-8',errors='strict')
        if not valid_arabic_text(text): parser.error('bounded Arabic text required')
    # Match the developer example and the verified standalone test in the isolated child.
    args.model_dir=args.model_dir.resolve(strict=True)
    os.chdir(args.model_dir)
    if args.resident:
        import contextlib,json
        from multimodal_assistant.neural_voice import speech_segments
        if not args.play: parser.error('resident speech requires --play')
        with contextlib.redirect_stdout(sys.stderr):
            engine=KemetoneEngine(args.model_dir)
    else:
        engine=KemetoneEngine(args.model_dir)
    def playback(pcm):
        import io,winsound
        buffer=io.BytesIO()
        with wave.open(buffer,'wb') as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(pcm)
        winsound.PlaySound(buffer.getvalue(),winsound.SND_MEMORY|winsound.SND_NODEFAULT)
    if args.resident:
        return serve_speech(engine, playback, sys.stdin.buffer, sys.stdout)
    if text is not None:
        playback(engine.synthesize(text))
        return
    target=ROOT/'voice-cache'/CACHE_VERSION
    target.mkdir(parents=True,exist_ok=True)
    for key in ([args.key] if args.key else PROMPTS):
        pcm=engine.synthesize(DIACRITIZED[key])
        path=target/(key+'-'+hashlib.sha256(PROMPTS[key].encode('utf-8')).hexdigest()[:16]+'.wav')
        fd,tmp=tempfile.mkstemp(dir=target,suffix='.tmp'); os.close(fd)
        try:
            with wave.open(tmp,'wb') as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
        print(key,round(len(pcm)/48000,3),path.name)
        if args.play: playback(pcm)

if __name__=='__main__': main()
