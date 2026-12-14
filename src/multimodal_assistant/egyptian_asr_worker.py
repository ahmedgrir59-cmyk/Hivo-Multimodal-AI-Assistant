"""Isolated faster-whisper CPU INT8 worker. No networking, no command execution."""
import base64
import io
import json
import math
import sys
import wave

MAX_FRAME=1100000

def decode(model, request):
    if not isinstance(request,dict) or set(request)!={'rate','pcm'}:raise ValueError('bad ASR frame')
    rate=request['rate']
    if type(rate) is not int or not 16000<=rate<=48000 or not isinstance(request['pcm'],str):raise ValueError('bad PCM rate')
    pcm=base64.b64decode(request['pcm'],validate=True)
    if not pcm or len(pcm)%2 or len(pcm)>rate*16:raise ValueError('bad PCM size')
    # In-memory WAV: faster-whisper/PyAV resamples to 16 kHz.
    buf=io.BytesIO()
    with wave.open(buf,'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(rate);f.writeframes(pcm)
    buf.seek(0)
    segments,_=model.transcribe(buf,language='ar',task='transcribe',beam_size=1,temperature=0.0,condition_on_previous_text=False,vad_filter=True,word_timestamps=False,max_new_tokens=128)
    texts=[]
    for seg in segments:
        # Never dispatch only a high-confidence fragment of a doubtful request.
        if not math.isfinite(seg.avg_logprob) or not math.isfinite(seg.no_speech_prob) or seg.avg_logprob < -1.0 or seg.no_speech_prob > .6:return ''
        texts.append(seg.text.strip())
    text=' '.join(t for t in texts if t).strip()
    if text.endswith('.') and text.count('.')==1 and not any(c in text for c in '?؟!؛;'):text=text[:-1].rstrip()
    return text if len(text)<=256 else ''


def main():
    if len(sys.argv)!=3:return 2
    threads=int(sys.argv[2])
    if not 1<=threads<=4:return 2
    from faster_whisper import WhisperModel
    model=WhisperModel(sys.argv[1],device='cpu',compute_type='int8',cpu_threads=threads,num_workers=1,local_files_only=True)
    while True:
        raw=sys.stdin.buffer.readline(MAX_FRAME+1)
        if not raw:return 0
        if len(raw)>MAX_FRAME or not raw.endswith(b'\n'):return 2
        print(json.dumps(decode(model,json.loads(raw)),ensure_ascii=True),flush=True)

if __name__=='__main__':raise SystemExit(main())
