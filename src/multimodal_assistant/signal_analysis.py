"""Local, bounded DSP analysis. It does not modify the Vosk input or record audio.

25 ms Hamming frames, 10 ms hop, pre-emphasis, RFFT power, triangular Mel
filterbank and orthonormal DCT-II. Input is explicitly supplied PCM16.
"""
from __future__ import annotations
import math
import wave
from pathlib import Path

def features(pcm: bytes, rate: int):
    import numpy as np
    if not isinstance(rate, int) or isinstance(rate, bool) or not 8000 <= rate <= 48000:
        raise ValueError("sample rate must be 8–48 kHz")
    if not isinstance(pcm, bytes) or not pcm or len(pcm)%2 or len(pcm)>2*rate*8:
        raise ValueError("provide mono PCM16, 0–8 seconds")
    x=np.frombuffer(pcm,dtype="<i2").astype(np.float64)/32768
    # Pre-emphasis avoids dominance by low-frequency energy.
    y=np.concatenate((x[:1],x[1:]-.97*x[:-1]))
    size=round(rate*.025); hop=round(rate*.010)
    count=max(1,1+math.ceil((len(y)-size)/hop))
    y=np.pad(y,(0,max(0,(count-1)*hop+size-len(y))))
    frames=y[np.arange(size)[None,:]+np.arange(count)[:,None]*hop]*np.hamming(size)
    nfft=1<<(size-1).bit_length()
    power=abs(np.fft.rfft(frames,n=nfft,axis=1))**2/nfft
    hz=np.fft.rfftfreq(nfft,1/rate)
    mel=lambda f:2595*np.log10(1+f/700)
    edges=700*(10**(np.linspace(0,mel(rate/2),28)/2595)-1)
    filters=np.stack([np.maximum(0,np.minimum((hz-l)/(c-l),(r-hz)/(r-c))) for l,c,r in zip(edges[:-2],edges[1:-1],edges[2:])])
    log_energy=np.log(np.maximum(power@filters.T,1e-12))
    idx=np.arange(26)+.5
    dct=np.cos(np.pi*np.arange(13)[:,None]*idx/26)*math.sqrt(2/26)
    dct[0]/=math.sqrt(2)
    mfcc=log_energy@dct.T
    return {"rate":rate,"samples":len(x),"frame_ms":25,"hop_ms":10,"rms":float(np.sqrt(np.mean(x*x))),
            "mfcc":mfcc,"power":power,"frequency_hz":hz}

def read_wav(path: str | Path):
    with wave.open(str(path),"rb") as w:
        rate=w.getframerate()
        if w.getnchannels()!=1 or w.getsampwidth()!=2 or not 8000<=rate<=48000 or w.getnframes()>8*rate:
            raise ValueError("expected mono PCM16 WAV, 8–48 kHz, <=8 s")
        pcm=w.readframes(w.getnframes())
    return pcm,rate

def synthetic_experiment():
    """Repeatable signal demonstration, not a speech-accuracy benchmark."""
    import numpy as np
    rate=16000; rng=np.random.default_rng(42)
    t=np.arange(rate)/rate
    clean=.28*np.sin(2*np.pi*440*t)+.12*np.sin(2*np.pi*880*t)
    noise=.06*rng.standard_normal(rate)
    noisy=clean+noise
    # Educational offline spectral gate: noise-only reference is known here.
    # A real microphone does not have this oracle; no claim of runtime denoising.
    def gate(x,n):
        nfft=512; hop=256; window=np.hanning(nfft)
        noise_ref=np.pad(n,(0,nfft))
        profile=np.mean([abs(np.fft.rfft(noise_ref[i:i+nfft]*window))**2 for i in range(0,len(n)-nfft+1,hop)],axis=0)
        data=np.pad(x,(nfft//2,nfft))
        out=np.zeros(len(data)); weight=np.zeros_like(out)
        for i in range(0,len(data)-nfft+1,hop):
            z=np.fft.rfft(data[i:i+nfft]*window)
            gain=np.sqrt(np.maximum(.05,1-1.5*profile/np.maximum(abs(z)**2,1e-12)))
            out[i:i+nfft]+=np.fft.irfft(z*gain,nfft)*window
            weight[i:i+nfft]+=window**2
        return (out/np.maximum(weight,1e-8))[nfft//2:nfft//2+len(x)]
    denoised=gate(noisy,noise)
    snr=lambda x:float(10*np.log10(np.sum(clean**2)/np.sum((x-clean)**2)))
    pcm=lambda x:(np.clip(x,-1,32767/32768)*32768).astype("<i2").tobytes()
    before=features(pcm(noisy),rate); after=features(pcm(denoised),rate)
    return {"kind":"synthetic signal with known clean reference; not live speech",
            "rate_hz":rate,"snr_before_db":snr(noisy),"snr_after_db":snr(denoised),
            "frames":int(before["mfcc"].shape[0]),"coefficients":13,
            "rms_before":before["rms"],"rms_after":after["rms"],
            "mfcc_mean_before":before["mfcc"].mean(axis=0).tolist(),
            "mfcc_mean_after":after["mfcc"].mean(axis=0).tolist()}

def main():
    import argparse,json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav",type=Path,help="optional local mono PCM16 WAV (no recording)")
    args=parser.parse_args()
    if args.wav:
        pcm,rate=read_wav(args.wav); f=features(pcm,rate)
        result={"kind":"user-selected WAV; no speech accuracy or denoising claim","rate_hz":rate,
                "rms":f["rms"],"frames":int(f["mfcc"].shape[0]),"coefficients":13,
                "mfcc_mean":f["mfcc"].mean(axis=0).tolist(),"mfcc_std":f["mfcc"].std(axis=0).tolist()}
    else:
        result=synthetic_experiment()
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
