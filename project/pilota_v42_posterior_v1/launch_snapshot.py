"""Immutable code snapshot; no overwrite on resume."""
from pathlib import Path
import shutil
import sys
import verifica_pacchetto

def snapshot(package, run):
    package,run=Path(package).resolve(),Path(run).resolve()
    if (run/'execution.lock').exists():
        raise RuntimeError('Run locked: review owner/job before resuming')
    verifica_pacchetto.verify(package)
    code=run/'code'
    if code.exists() and any(code.iterdir()):
        verifica_pacchetto.verify(code)
        if (code/'SHA256SUMS').read_bytes()!=(package/'SHA256SUMS').read_bytes():
            raise RuntimeError('Code differs: use a new run; existing snapshot preserved')
        return code
    code.mkdir(parents=True,exist_ok=True)
    for f in package.iterdir():
        if f.is_file(): shutil.copy2(f,code/f.name)
    verifica_pacchetto.verify(code)
    return code

if __name__=='__main__':
    print(snapshot(sys.argv[1],sys.argv[2]))
