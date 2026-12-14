"""Read only a conservative subset of MS-SHLLINK local executable LinkInfo.

Never resolves, invokes or trusts a shortcut. Only the direct path is offered
for the existing separate hash-bound approval; arguments and network links are
rejected rather than silently changing their meaning.
"""
import ntpath
import os
from pathlib import Path
import re
import stat
import struct

_CLSID=bytes.fromhex('0114020000000000c000000000000046')
_MAX=128*1024
# HasArguments, ForceNoLinkInfo, HasExpString, RunInSeparateProcess,
# HasDarwinID, RunAsUser, ForceUNCName, RunWithShimLayer, PreferEnvironmentPath.
_DENIED_FLAGS=0x20|0x100|0x200|0x400|0x1000|0x2000|0x10000|0x20000|0x02000000

def _u32(buf,off):return struct.unpack_from('<I',buf,off)[0]

def _string(buf,offset,header,wide=False):
    if not header<=offset<len(buf):raise ValueError('offset')
    if wide:
        for i in range(offset,len(buf)-1,2):
            if buf[i:i+2]==b'\0\0':return buf[offset:i].decode('utf-16-le','strict')
    else:
        end=buf.find(b'\0',offset)
        if end>=0:return buf[offset:end].decode('ascii','strict')
    raise ValueError('unterminated string')


def local_executable_path(raw):
    """Return a syntactically local Windows path, not a verified filesystem path."""
    if not isinstance(raw,bytes) or not 76<=len(raw)<=_MAX:return None
    try:
        if _u32(raw,0)!=76 or raw[4:20]!=_CLSID:return None
        flags=_u32(raw,20)
        if not flags&2 or flags&_DENIED_FLAGS:return None
        start=76
        if flags&1:start+=2+struct.unpack_from('<H',raw,start)[0]
        size=_u32(raw,start)
        if not 28<=size<=len(raw)-start:return None
        info=raw[start:start+size];header=_u32(info,4)
        if not (header==28 or 36<=header<=size):return None
        if _u32(info,8)!=1 or _u32(info,20)!=0:return None
        # VolumeID must be within the local LinkInfo and complete.
        vol=_u32(info,12)
        if not header<=vol<=size-16 or not 16<=_u32(info,vol)<=size-vol:return None
        baseoff,suffixoff=_u32(info,16),_u32(info,24)
        wide=header>=36 and _u32(info,28)!=0 and _u32(info,32)!=0
        if wide:baseoff,suffixoff=_u32(info,28),_u32(info,32)
        base=_string(info,baseoff,header,wide);suffix=_string(info,suffixoff,header,wide)
        if not re.match(r'^[A-Za-z]:\\',base) or '/' in base or '%' in base:return None
        if suffix:
            if ntpath.isabs(suffix) or ntpath.splitdrive(suffix)[0] or '/' in suffix or '%' in suffix or base.casefold().endswith('.exe'):return None
            base=ntpath.join(base,suffix)
        if not base.casefold().endswith('.exe') or len(base)>1024:return None
        components=base[3:].split('\\')
        if any(not x or x in ('.','..') or x.endswith((' ','.')) or any(ord(c)<32 or c in ':*?"<>|' for c in x) for x in components):return None
        return base
    except (ValueError,UnicodeError,struct.error,IndexError):return None


def _ordinary(path, directory=False):
    try:
        for item in (path,*path.parents):
            info=item.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&0x400:return False
        return path.is_dir() if directory else path.is_file()
    except OSError:return False


def discover_shortcut_executables(shortcut_roots=None, executable_roots=None, *, limit=1200):
    if type(limit) is not int or not 1<=limit<=5000:raise ValueError('invalid shortcut limit')
    from .approved_apps import install_roots,_safe_path,normalized_name
    if shortcut_roots is None:
        if os.name!='nt':return ()
        shortcut_roots=[Path(os.environ[k])/'Microsoft'/'Windows'/'Start Menu'/'Programs' for k in ('APPDATA','PROGRAMDATA') if os.environ.get(k)]
    roots=tuple(install_roots() if executable_roots is None else executable_roots)
    pending=[Path(r) for r in shortcut_roots];seen={};inspected=0
    while pending and inspected<limit:
        root=pending.pop()
        if not _ordinary(root,True):continue
        try:
            with os.scandir(root) as entries:
                for entry in entries:
                    if inspected>=limit:break
                    inspected+=1;p=Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        if _ordinary(p,True):pending.append(p)
                    elif p.suffix.casefold()=='.lnk' and _ordinary(p):
                        try:
                            with p.open('rb') as stream:raw=stream.read(_MAX+1)
                            target=local_executable_path(raw);name=normalized_name(p.stem)
                            if target and name:
                                verified=_safe_path(target,roots)
                                seen[(name,str(verified).casefold())]=(name,verified)
                        except (OSError,ValueError,TypeError):continue
        except OSError:continue
    return tuple(sorted(seen.values(),key=lambda x:(x[0],str(x[1]).casefold())))
