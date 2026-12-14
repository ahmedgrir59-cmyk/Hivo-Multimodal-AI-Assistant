"""Isolated llama.cpp CPU worker. Called only by explicitly configured ChatJob."""
import json
import os
import sys
import time


def main():
    if len(sys.argv) not in (3,4) or (len(sys.argv)==4 and sys.argv[3]!="--resident"):
        return 2
    resident = len(sys.argv)==4
    def decode(raw):
        if len(raw)>16384: raise ValueError('request too large')
        messages=json.loads(raw.decode('utf-8'))
        stream=False
        if isinstance(messages,dict) and set(messages)=={'messages','stream'} and messages['stream'] is True and resident:
            stream=True;messages=messages['messages']
        if not isinstance(messages,list) or not 2<=len(messages)<=6: raise ValueError('invalid messages')
        if any(not isinstance(m,dict) or set(m)!={'role','content'} or not isinstance(m['content'],str) for m in messages): raise ValueError('invalid message')
        return messages,stream
    if not resident:
        messages,stream=decode(sys.stdin.buffer.read(16385))
    threads=int(sys.argv[2])
    if not 1<=threads<=4:
        return 2
    # Import the shared validator from the trusted installed source, not cwd.
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from multimodal_assistant.local_chat import completed_reply, early_sentence, answer_text
    import llama_cpp
    from llama_cpp import Llama
    # CPU default; offload only when the approved runtime reports support.
    supported=getattr(llama_cpp,'llama_supports_gpu_offload',None)
    try: requested=int(os.environ.get('HIVO_INTERNAL_GPU_LAYERS','0'))
    except ValueError:requested=0
    layers=requested if -1<=requested<=64 and callable(supported) and supported() else 0
    model_started=time.monotonic()
    def load(n):
        return Llama(model_path=sys.argv[1], n_ctx=2048, n_batch=128, n_threads=threads,
                     n_threads_batch=threads, n_gpu_layers=n, verbose=False, chat_format="chatml" if "qwen3-4b-instruct-2507" in os.path.basename(sys.argv[1]).lower() else None)
    try:model=load(layers)
    except (RuntimeError,ValueError,OSError):
        if not layers:raise
        print('GPU_LOAD_FAILED_CPU_RETRY',file=sys.stderr,flush=True)
        model=load(0);layers=0
    if os.environ.get('HIVO_CANDIDATE_PROBE')=='1':print(f'CHAT_GPU_LAYERS_ACTUAL={layers}',file=sys.stderr,flush=True)
    if os.environ.get("HIVO_CANDIDATE_PROBE")=="1": print(f"CHAT_LOAD_SECONDS={time.monotonic()-model_started:.2f}",file=sys.stderr,flush=True)
    try:
        def respond(messages,stream=False):
            system=messages[0]["content"]
            structured=system.startswith(("Classify","Read only"))
            prompt=messages[-1]['content']
            # Limit ordinary voice turns; explicit requests for explanation retain room.
            detailed=any(word in prompt for word in ('اشرح','شرح','بالتفصيل','مثال','ازاي','إزاي','ليه','لماذا','احكي'))
            budget=24 if system.startswith("Classify") else (160 if system.startswith("Read only") else (96 if detailed else 56))
            started=time.monotonic()
            sampling=dict(temperature=0.1,top_p=0.9,repeat_penalty=1.08) if structured else dict(temperature=0.7,top_p=0.8,top_k=20,min_p=0.0,repeat_penalty=1.05)
            if stream and not structured:
                raw='';sent=False;reason=None
                chunks=model.create_chat_completion(messages=messages,max_tokens=budget,stream=True,**sampling)
                for frame in chunks:
                    choice=frame['choices'][0]
                    token=choice.get('delta',{}).get('content') or ''
                    if not isinstance(token,str):raise ValueError('invalid token')
                    raw+=token
                    if len(raw)>4096:raise ValueError('stream too long')
                    reason=choice.get('finish_reason') or reason
                    if not sent:
                        part=early_sentence(raw,prompt)
                        if part:
                            print(json.dumps({'partial':part},ensure_ascii=True),flush=True);sent=True
                value=completed_reply(raw,reason) or ''
                value=answer_text(value,prompt) or ''
                if os.environ.get('HIVO_CANDIDATE_PROBE')=='1':print(f'CHAT_TURN_SECONDS={time.monotonic()-started:.2f}',file=sys.stderr,flush=True)
                print(json.dumps(value,ensure_ascii=True),flush=True)
                return
            reply=model.create_chat_completion(messages=messages, max_tokens=budget, **sampling)
            if os.environ.get('HIVO_CANDIDATE_PROBE')=='1': print(f'CHAT_TURN_SECONDS={time.monotonic()-started:.2f}',file=sys.stderr,flush=True)
            choice=reply['choices'][0]
            value=choice['message']['content']
            if not isinstance(value,str): raise ValueError('invalid reply')
            if structured:
                value=value if len(value)<=320 and choice.get('finish_reason')!='length' else ''
            else:
                value=completed_reply(value,choice.get('finish_reason')) or ''
            print(json.dumps(value,ensure_ascii=True),flush=True)
        if resident:
            while True:
                raw=sys.stdin.buffer.readline(16385)
                if not raw: break
                if not raw.endswith(b'\n'): return 2
                respond(*decode(raw))
        else: respond(messages,stream)
    finally:
        model.close()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
