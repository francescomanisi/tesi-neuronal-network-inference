"""Write the report archive outside the run, then move it atomically inside."""
import argparse,os,tarfile,tempfile
from pathlib import Path

def archive(out):
    out=Path(out).resolve()
    if not (out/'STATUS.txt').is_file() or not (out/'inputs/INPUT_MANIFEST.json').is_file():raise ValueError('Not a prepared run')
    target=out/'report_gigante_training_regimi5.tar.gz'
    fd,name=tempfile.mkstemp(prefix='gigante_regimi5_',suffix='.tar.gz',dir=out.parent);os.close(fd);tmp=Path(name)
    def keep(item):
        parts=Path(item.name).parts
        if any(p in ['bin','__pycache__','matplotlib_cache'] for p in parts):return None
        if item.name.endswith(('.tar.gz','.tar.gz.tmp','.pyc')):return None
        if item.issym() or item.islnk():raise ValueError('Unexpected link in run')
        return item
    try:
        with tarfile.open(tmp,'w:gz') as tar:tar.add(out,arcname='report_gigante_training_regimi5',filter=keep)
        tmp.replace(target)
    finally:tmp.unlink(missing_ok=True)
    print('Report:',target,flush=True);return target

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();archive(a.out)
