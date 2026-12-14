"""Read-only, bounded Start menu inventory. Never opens a discovered shortcut."""
import os
import stat
from pathlib import Path


def _ordinary_directory(path):
    try:
        info=path.lstat()
        return stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode) and not getattr(info,'st_file_attributes',0)&0x400
    except OSError:
        return False


def discover_shortcuts(roots, limit=2000):
    names = set()
    inspected = 0
    for root in roots:
        if not _ordinary_directory(root):
            continue
        for base, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if _ordinary_directory(Path(base)/d))
            inspected += 1
            for name in sorted(files):
                inspected += 1
                if inspected > limit:
                    return tuple(sorted(names, key=str.casefold))
                path = Path(name)
                if path.suffix.casefold()=='.lnk':
                    names.add(path.stem)
            if inspected > limit:
                return tuple(sorted(names,key=str.casefold))
    return tuple(sorted(names,key=str.casefold))


def registry_display_names(limit=1000):
    """Read only DisplayName, never uninstall commands or registry values as code."""
    if os.name!='nt':return ()
    import winreg
    names=set(); inspected=0
    for hive in (winreg.HKEY_CURRENT_USER,winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY,winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(hive,r'SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall',0,winreg.KEY_READ|view) as parent:
                    for index in range(winreg.QueryInfoKey(parent)[0]):
                        if inspected>=limit:return tuple(sorted(names,key=str.casefold))
                        inspected+=1
                        try:
                            with winreg.OpenKey(parent,winreg.EnumKey(parent,index)) as key:
                                name,_=winreg.QueryValueEx(key,'DisplayName')
                            if isinstance(name,str) and 0<len(name)<=160 and name.isprintable():names.add(name)
                        except OSError:continue
            except OSError:continue
    return tuple(sorted(names,key=str.casefold))


def installed_app_names():
    roots = [Path(os.environ[k])/'Microsoft'/'Windows'/'Start Menu'/'Programs'
             for k in ('APPDATA','PROGRAMDATA') if os.environ.get(k)]
    return tuple(sorted(set(discover_shortcuts(roots))|set(registry_display_names()),key=str.casefold))
