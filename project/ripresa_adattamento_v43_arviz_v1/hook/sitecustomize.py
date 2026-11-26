"""Process-local cache redirection; no scientific imports, stubs or patches."""
import os
from pathlib import Path
import tempfile

def configure():
    parent=os.environ.get('AUTOMIND_ARVIZ_CACHE_ROOT')
    if not parent:return
    os.environ.pop('AUTOMIND_ARVIZ_CACHE_ACTIVE',None)
    base=Path(parent)
    if not base.is_absolute():raise RuntimeError('Recovery cache root must be absolute')
    base.mkdir(parents=True,exist_ok=True)
    private=Path(tempfile.mkdtemp(prefix='pid%d_'%os.getpid(),dir=base))
    os.environ['XDG_CACHE_HOME']=str(private)
    # Startup errors in sitecustomize can be printed and ignored by Python.
    # The controller and each real import probe require this per-PID sentinel.
    os.environ['AUTOMIND_ARVIZ_CACHE_ACTIVE']=str(os.getpid())
configure()
