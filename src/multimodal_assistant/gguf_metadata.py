"""Bounded GGUF v2/v3 metadata reader. No tensor loading or remote input."""
import struct

def block_count(path):
    sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    try:
        with open(path,'rb') as f:
            def read(n):
                if n<0 or f.tell()+n>32*1024*1024:raise ValueError()
                b=f.read(n)
                if len(b)!=n:raise ValueError()
                return b
            def num(fmt):return struct.unpack('<'+fmt,read(struct.calcsize('<'+fmt)))[0]
            def string(keep=False):
                n=num('Q')
                if keep and n>4096:raise ValueError()
                b=read(n)
                return b.decode('utf-8') if keep else None
            def skip(kind):
                if kind in sizes:read(sizes[kind])
                elif kind==8:string()
                elif kind==9:
                    inner,n=num('I'),num('Q')
                    if n>1000000:raise ValueError()
                    if inner in sizes:read(n*sizes[inner])
                    elif inner==8:
                        for _ in range(n):string()
                    else:raise ValueError()
                else:raise ValueError()
            if read(4)!=b'GGUF' or num('I') not in (2,3):return None
            num('Q');count=num('Q')
            if count>10000:return None
            architecture=None;blocks={}
            for _ in range(count):
                key=string(True);kind=num('I')
                if key=='general.architecture' and kind==8:architecture=string(True)
                elif key.endswith('.block_count') and kind==4:blocks[key]=num('I')
                else:skip(kind)
                if architecture and architecture+'.block_count' in blocks:
                    result=blocks[architecture+'.block_count']
                    return result if 8<=result<=128 else None
    except (OSError,ValueError,UnicodeError,struct.error):pass
    return None
