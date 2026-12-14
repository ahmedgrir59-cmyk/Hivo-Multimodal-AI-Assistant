"""Consent-based same-PCM Arabic ASR comparison, no commands or saved recordings.
The parent uses sounddevice; engines run in their existing isolated environments.
Only after the owner is present, stop Hivo and run with --consent-microphone.
"""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import time

RATE=16000
PHRASES=("يا هيفو", "يا هيفو", "يا هيفو انزل تحت", "يا هيفو افتح المفكرة",
         "يا هيفو كبر شوية", "يا هيفو", "يا هيفو", "يا هيفو", "يا هيفو", "يا هيفو",
         "انزل تحت", "مش يا هيفو", "قال يا هيفو", "افتح المفكرة", "هو فين", "صباح الخير",
         "اقفل النافذة", "مش عايز انزل", "يا يوسف", "الجو جميل")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from multimodal_assistant.voice_session import would_wake
from multimodal_assistant.text_command_parser import EgyptianTextCommandParser
from multimodal_assistant.audio_input import VoskUtteranceDecoder

def normalize(text):
    return EgyptianTextCommandParser._normalize(text.strip(' .,!?،؟؛')) or ''

def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1): new.append(min(new[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]

def metrics(reference, transcript):
    ref,got=normalize(reference),normalize(transcript)
    return {'exact':ref==got,'word_errors':distance(ref.split(),got.split()),'reference_words':len(ref.split()),
            'expected_wake':would_wake(reference),
            'observed_wake':would_wake(transcript)}

def decode_vosk_trial(recognizer, data):
    # Use the actual production utterance policy, not a more permissive
    # concatenation that can inflate measured wake/command acceptance.
    class NoActions:
        def dispatch(self, text, *, timestamp):
            return None
    decoder=VoskUtteranceDecoder(recognizer,NoActions(),sample_rate_hz=RATE)
    for offset in range(0,len(data),3200):
        decoder.feed(data[offset:offset+3200],sample_rate_hz=RATE,captured_at=time.monotonic())
    result=decoder.finish()
    return {'text':result.transcript or '', 'rejection_reason':result.rejection_reason}

def child(engine,model):
    samples=json.loads(sys.stdin.buffer.read().decode('utf-8'))
    start=time.perf_counter()
    if engine=='vosk':
        import vosk
        vosk.SetLogLevel(-1); backend=vosk.Model(str(model))
        def decode(data):
            return decode_vosk_trial(vosk.KaldiRecognizer(backend,RATE),data)
    else:
        from multimodal_assistant.whisper_backend import load_factory
        factory=load_factory(model)
        def decode(data):
            return decode_vosk_trial(factory(RATE),data)
    init=time.perf_counter()-start;results=[]
    for sample in samples:
        data=base64.b64decode(sample,validate=True)
        if not 0<len(data)<=RATE*2*8 or len(data)%2: raise ValueError('invalid PCM')
        start=time.perf_counter();trial=decode(data)
        results.append(dict(trial,decode_seconds=round(time.perf_counter()-start,4)))
    print(json.dumps({'init_seconds':round(init,4),'trials':results},ensure_ascii=True))

def run_engine(engine,python,model,samples):
    if not python.is_file() or not model.is_dir(): raise SystemExit('Missing approved local '+engine+' environment/model')
    result=subprocess.run([str(python.resolve()),'-B',str(Path(__file__).resolve()),'--child',engine,'--model',str(model.resolve())],
                          input=json.dumps(samples).encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=300,check=False)
    if result.returncode: raise RuntimeError(engine+' failed: '+result.stderr.decode(errors='replace')[-1000:])
    return json.loads(result.stdout.decode())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--child',choices=['vosk','whisper']);p.add_argument('--model',type=Path)
    p.add_argument('--consent-microphone',action='store_true');p.add_argument('--vosk-python',type=Path);p.add_argument('--whisper-python',type=Path)
    p.add_argument('--vosk-model',type=Path);p.add_argument('--whisper-model',type=Path);p.add_argument('--seconds',type=float,default=4)
    p.add_argument('--smoke',action='store_true',help='4 trials only; not acceptance')
    args=p.parse_args()
    if args.child: return child(args.child,args.model)
    if not args.consent_microphone or not all((args.vosk_python,args.whisper_python,args.vosk_model,args.whisper_model)) or not 2<=args.seconds<=8:
        p.error('explicit microphone consent, both local Python/model paths and 2-8 seconds required')
    for py,model in ((args.vosk_python,args.vosk_model),(args.whisper_python,args.whisper_model)):
        if not py.is_file() or not model.is_dir():
            p.error('Both local engine paths must exist before microphone capture.')
    for name in ('tiny-encoder.int8.onnx','tiny-decoder.int8.onnx','tiny-tokens.txt'):
        if not (args.whisper_model/name).is_file():
            p.error('Missing local Whisper asset: '+name)
    import sounddevice as sd
    phrases=PHRASES if not args.smoke else (PHRASES[0],PHRASES[2],PHRASES[10],PHRASES[11]);samples=[]
    for phrase in phrases:
        input('Say '+phrase+' after pressing Enter (Ctrl+C cancels): ')
        print('Listening...',flush=True)
        with sd.RawInputStream(samplerate=RATE,channels=1,dtype='int16') as stream:
            pcm,overflow=stream.read(int(args.seconds*RATE))
            if overflow: raise RuntimeError('Microphone overflow; trial invalid')
        samples.append(base64.b64encode(bytes(pcm)).decode('ascii'))
    for engine,py,model in [('vosk',args.vosk_python,args.vosk_model),('whisper',args.whisper_python,args.whisper_model)]:
        outcome=run_engine(engine,py,model,samples);rows=outcome['trials'];stats=[metrics(r,t['text']) for r,t in zip(phrases,rows,strict=True)]
        print(engine, json.dumps({'init_seconds':outcome['init_seconds'],'trials':[dict(reference=r,**t,**s) for r,t,s in zip(phrases,rows,stats,strict=True)],
          'exact':sum(s['exact'] for s in stats),'wake_hits':sum(s['expected_wake'] and s['observed_wake'] for s in stats),
          'false_wakes':sum(not s['expected_wake'] and s['observed_wake'] for s in stats),'total':len(stats)},ensure_ascii=False))
    samples.clear()

if __name__=='__main__': main()
