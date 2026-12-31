"""Content-addressed, atomic output for user-supplied benchmark methods."""
from pathlib import Path
import hashlib
import importlib
import importlib.util
import os
import platform
import sys
import tempfile
import numpy as np
import scipy
import sklearn


def source(spec):
    module,attr=spec.split(':')
    if not attr.isidentifier() or not all(p.isidentifier() for p in module.split('.')):
        raise ValueError('Expected module:callable')
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0,str(Path.cwd()))
    spec_obj=importlib.util.find_spec(module)
    if spec_obj is None or not spec_obj.origin:
        raise ImportError(module)
    return spec_obj,Path(spec_obj.origin).resolve(),attr


def method(spec):
    """Compile the requested source directly so a same-size edit within one second is visible."""
    info,path,name=source(spec)
    if path.suffix!='.py':
        return getattr(importlib.import_module(info.name),name)
    mod=importlib.util.module_from_spec(info)
    old=sys.modules.get(info.name)
    sys.modules[info.name]=mod
    try:
        exec(compile(path.read_bytes(),str(path),'exec'),mod.__dict__)
    except BaseException:
        if old is not None:sys.modules[info.name]=old
        else:sys.modules.pop(info.name,None)
        raise
    return getattr(mod,name)


def signature(kind,spec,table_file,tag=''):
    """A method is identified by its full module, bytes and dependencies, not its short name."""
    _,path,name=source(spec)
    h=hashlib.sha256()
    def add(blob):
        h.update(len(blob).to_bytes(8,'big')); h.update(blob)
    add(repr(('bench-v2',kind,spec,tag,platform.python_version(),np.__version__,
              scipy.__version__,sklearn.__version__)).encode())
    folder=Path(__file__).resolve().parent
    add(path.read_bytes())
    for base in dict.fromkeys((folder,path.parent)):
        for p in sorted(base.glob('*.py')):
            add(p.name.encode()); add(p.read_bytes())
    add((folder/'clock_columns.json').read_bytes())
    add(Path(table_file).read_bytes())
    return h.hexdigest()


def valid(path,version,names):
    """Load all arrays to trigger CRC validation, including after an interrupted copy."""
    try:
        with np.load(path,allow_pickle=False) as z:
            if z['cache_version'].item()!=version or list(z['names'])!=list(names):return False
            data=[k for k in z.files if '|' in k and not k.startswith('at|')]
            if not data:return False
            for k in z.files:
                v=z[k]
                if k in data and (v.ndim!=2 or v.shape[1]!=len(names)):return False
        return True
    except Exception:
        return False


def commit(path,version,**arrays):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.tmp',delete=False) as handle:
            tmp=Path(handle.name)
            np.savez_compressed(handle,cache_version=version,**arrays)
        os.replace(tmp,path)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
