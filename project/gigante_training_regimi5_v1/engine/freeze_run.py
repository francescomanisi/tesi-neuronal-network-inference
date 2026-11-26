"""Freeze on submission, so queued jobs cannot pick up later source edits."""
import sys,shutil
from pathlib import Path
from core import ROOT

def freeze(run):
    if not run or not all(x.isalnum() or x=='_' for x in run):raise ValueError('run name')
    out=(ROOT/'runs'/run).resolve()
    if not out.is_relative_to(ROOT/'runs') or not out.is_dir():raise ValueError('run directory')
    code=out/'code'
    if code.exists():raise FileExistsError('Snapshot exists; use resume script')
    code.mkdir()
    for pattern in ['*.py','*.sh','*.md','requirements.txt','MANIFEST_SHA256.json']:
        for f in ROOT.glob(pattern):shutil.copy2(f,code/f.name)
    for folder in ['configs','source','tests','hpc']:shutil.copytree(ROOT/folder,code/folder)
    shutil.copy2(ROOT/'hpc/job.sh',out/'job_snapshot.sh')

if __name__=='__main__':freeze(sys.argv[1])
