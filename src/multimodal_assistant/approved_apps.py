"""Explicit launch approvals for installed executables, never learned from speech.

Discovery is read-only. A named approval is bound to a local executable hash,
not a command line. Dynamic apps are launch-only: no external input permission.
"""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import os
import re
import sqlite3
import stat
from .text_command_parser import EgyptianTextCommandParser

_DENIED = frozenset(('cmd.exe','powershell.exe','pwsh.exe','wscript.exe','cscript.exe','mshta.exe',
                     'rundll32.exe','regsvr32.exe','python.exe','pythonw.exe','node.exe','bash.exe',
                     'sh.exe','wsl.exe','msiexec.exe','schtasks.exe','reg.exe','control.exe',
                     'taskmgr.exe','explorer.exe','mmc.exe','certutil.exe','curl.exe'))


def install_roots():
    roots = [Path(os.environ[k]) for k in ('ProgramFiles','ProgramFiles(x86)') if os.environ.get(k)]
    if os.environ.get('LOCALAPPDATA'):
        roots.append(Path(os.environ['LOCALAPPDATA'])/'Programs')
    return tuple(roots)


def local_registry_path():
    return Path(os.environ.get('LOCALAPPDATA') or Path.home()/'.local/share')/'Hivo'/'approved-apps.sqlite3'


def normalized_name(value):
    if not isinstance(value,str) or not 1<=len(value)<=64:
        return None
    name=EgyptianTextCommandParser._normalize(value)
    if not name:
        return None
    name=name.casefold()
    if name.endswith('.exe'):
        name=name[:-4]
    if not 0<len(name)<=64 or not all(c.isalnum() or c in ' -_+.' for c in name):
        return None
    if set(name.split()) & {'مش','لا','ما','بلاش','وبعدين','ثم','او','ولا','not','no','and','or','then','وقف','اقفل','احذف','هيفو','احفظ','الغاء'}:
        return None
    return name


def _safe_path(value, roots):
    """Local absolute regular .exe below a configured install root, no reparse points."""
    p=Path(value)
    if not p.is_absolute() or p.suffix.casefold()!='.exe' or p.name.casefold() in _DENIED:
        raise ValueError('not an eligible installed executable')
    if str(p).startswith(('\\\\','//')) or '..' in p.parts:
        raise ValueError('network/traversal paths are forbidden')
    if any(':' in part or part.endswith((' ','.')) or any(ord(c)<32 for c in part) for part in p.parts[1:]):
        raise ValueError('ambiguous executable path component')
    for part in (p,*p.parents):
        info=part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&0x400:
            raise ValueError('reparse point in app path')
    p=p.resolve(strict=True)
    if not p.is_file() or not any(p.is_relative_to(root.resolve(strict=True)) for root in roots if root.is_dir()):
        raise ValueError('outside supported installation roots')
    if p.stat().st_size > 128*1024*1024 or p.stat().st_size < 2:
        raise ValueError('executable exceeds approval size bounds')
    return p


def _fingerprint(p):
    before=p.stat();digest=hashlib.sha256()
    with p.open('rb') as f:
        if f.read(2)!=b'MZ': raise ValueError('not a Windows executable header')
        f.seek(0)
        total=0
        for chunk in iter(lambda:f.read(1024*1024),b''):
            total+=len(chunk)
            if total>128*1024*1024:raise ValueError('executable grew beyond approval bound')
            digest.update(chunk)
    after=p.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino,before.st_dev)!=(after.st_size,after.st_mtime_ns,after.st_ino,after.st_dev):
        raise ValueError('executable changed during approval check')
    return digest.hexdigest()


@dataclass(frozen=True)
class LaunchApproval:
    name: str
    path: str
    sha256: str


class ApprovedApps:
    LIMIT=100
    def __init__(self, path, roots=None):
        self.path=Path(path)
        self.roots=tuple(install_roots() if roots is None else roots)

    def _db(self):
        from contextlib import contextmanager
        @contextmanager
        def connection():
            db=sqlite3.connect(self.path,timeout=.2)
            try:
                with db:
                    db.execute('PRAGMA secure_delete=ON')
                    yield db
            finally:db.close()
        return connection()

    def approve(self, name, path, *, confirmed=False):
        key=normalized_name(name)
        if confirmed is not True or key is None:
            raise ValueError('explicit approval and eligible name required')
        p=_safe_path(path,self.roots);digest=_fingerprint(p)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS apps (name TEXT PRIMARY KEY, path TEXT NOT NULL, sha256 TEXT NOT NULL)')
            if db.execute('SELECT 1 FROM apps WHERE name=?',(key,)).fetchone() is None and db.execute('SELECT COUNT(*) FROM apps').fetchone()[0]>=self.LIMIT:
                raise ValueError('approved app limit reached')
            db.execute('INSERT INTO apps VALUES (?,?,?) ON CONFLICT(name) DO UPDATE SET path=excluded.path,sha256=excluded.sha256',(key,str(p),digest))
        return key

    def names(self):
        if not self.path.is_file():return ()
        try:
            with self._db() as db:rows=db.execute('SELECT name FROM apps ORDER BY name LIMIT ?',(self.LIMIT,)).fetchall()
            return tuple(row[0] for row in rows if normalized_name(row[0])==row[0])
        except (OSError,sqlite3.Error):return ()

    def resolve_name(self, text):
        key=normalized_name(text)
        if key is None:return None
        names=self.names()
        if key in names:return key
        alternate=key[len('برنامج '):] if key.startswith('برنامج ') else 'برنامج '+key
        return alternate if alternate in names else None

    def request(self, text):
        name=self.resolve_name(text)
        if name is None:return None
        try:
            with self._db() as db:row=db.execute('SELECT path,sha256 FROM apps WHERE name=?',(name,)).fetchone()
            if row and isinstance(row[0],str) and isinstance(row[1],str) and re.fullmatch('[0-9a-f]{64}',row[1]):
                return LaunchApproval(name,row[0],row[1])
        except (OSError,sqlite3.Error):pass
        return None

    def executable(self, name, *, approval=None):
        key=normalized_name(name)
        if key is None or key!=name or not self.path.is_file():return None
        try:
            with self._db() as db:row=db.execute('SELECT path,sha256 FROM apps WHERE name=?',(key,)).fetchone()
            if not row or not isinstance(row[1],str) or re.fullmatch('[0-9a-f]{64}',row[1]) is None:return None
            if approval is not None and (not isinstance(approval,LaunchApproval) or approval!=LaunchApproval(key,row[0],row[1])):return None
            p=_safe_path(row[0],self.roots)
            return p if _fingerprint(p)==row[1] else None
        except (OSError,ValueError,TypeError,sqlite3.Error):return None

    def revoke(self, name):
        key=normalized_name(name)
        if key is not None and self.path.is_file():
            with self._db() as db:db.execute('DELETE FROM apps WHERE name=?',(key,))


def discover_registered_executables(limit=512):
    """Bounded Windows App Paths inventory, no Shell/Uninstall command execution."""
    if os.name!='nt':return ()
    import winreg
    seen={};roots=install_roots();inspected=0
    for hive in (winreg.HKEY_CURRENT_USER,winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY,winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(hive,r'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths',0,winreg.KEY_READ|view) as parent:
                    for index in range(winreg.QueryInfoKey(parent)[0]):
                        if inspected>=limit:return tuple(sorted(seen.values(),key=lambda x:(x[0].casefold(),str(x[1]).casefold())))
                        inspected+=1
                        try:
                            name=winreg.EnumKey(parent,index)
                            with winreg.OpenKey(parent,name) as sub:value,typ=winreg.QueryValueEx(sub,'')
                            if typ not in (winreg.REG_SZ,winreg.REG_EXPAND_SZ) or not isinstance(value,str):continue
                            value=winreg.ExpandEnvironmentStrings(value) if typ==winreg.REG_EXPAND_SZ else value
                            p=_safe_path(value.strip('"'),roots)
                            label=normalized_name(name)
                            if label:seen[(label,str(p).casefold())]=(label,p)
                        except (OSError,ValueError,TypeError):continue
            except OSError:continue
    return tuple(sorted(seen.values(),key=lambda x:(x[0].casefold(),str(x[1]).casefold())))


def discover_install_executables(roots=None, *, limit=2000, depth=3):
    """Read-only bounded scan. Names are candidates, never launch authority."""
    if type(limit) is not int or not 0<limit<=10000 or type(depth) is not int or not 0<=depth<=5:
        raise ValueError('invalid scan bounds')
    roots=tuple(install_roots() if roots is None else roots)
    candidates={}
    inspected=0
    # BFS finds top-level app binaries before large nested dependency trees.
    from collections import deque
    pending=deque()
    for root in roots:
        try:
            root=Path(root)
            info=root.lstat()
            if root.is_absolute() and stat.S_ISDIR(info.st_mode) and not getattr(info,'st_file_attributes',0)&0x400 and not stat.S_ISLNK(info.st_mode):
                pending.append((root,0))
        except OSError: pass
    while pending and inspected<limit:
        folder,level=pending.popleft()
        try:
            info=folder.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info,'st_file_attributes',0)&0x400: continue
            with os.scandir(folder) as entries:
                for entry in entries:
                    if inspected>=limit: break
                    inspected+=1
                    try:
                        info=entry.stat(follow_symlinks=False)
                        if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&0x400: continue
                        path=Path(entry.path)
                        if stat.S_ISDIR(info.st_mode) and level<depth:
                            pending.append((path,level+1))
                        elif stat.S_ISREG(info.st_mode) and path.suffix.casefold()=='.exe':
                            name=normalized_name(path.stem)
                            if name is None or any(token in name for token in ('uninstall','unins','setup','installer','updater','update','crashreport')): continue
                            eligible=_safe_path(path,roots)
                            candidates[(name,str(eligible).casefold())]=(name,eligible)
                    except (OSError,ValueError,TypeError): continue
        except OSError: continue
    return tuple(sorted(candidates.values(),key=lambda x:(x[0],str(x[1]).casefold())))
