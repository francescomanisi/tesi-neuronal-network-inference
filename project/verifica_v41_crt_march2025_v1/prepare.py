"""Mechanical migration and reproducible packaging; does not edit detector sources."""
from pathlib import Path
import hashlib
import zipfile
import re

ROOT = Path(__file__).resolve().parent

def main():
    p = ROOT / 'run.py'
    s = re.sub(r'v4(?!1)', 'v41', p.read_text(encoding='utf-8'))
    s = s.replace("SEED = 20261014", "SEED = 20261016")
    s = s.replace('Finestre NUOVE M.., da sara_march2025.zip (Mesh-MEA), mai usate per la v41',
                  'Finestre M.., da sara_march2025.zip. Se gia viste/annotate, dichiararlo: non sono cieche')
    s = s.replace("state = 'complete' if not failures and not render_errors", "state = 'complete' if processed and mapping and not failures and not render_errors")
    s = s.replace('return 3 if failures or render_errors else 0', 'return 3 if not processed or not mapping or failures or render_errors else 0')
    p.write_text(s, encoding='utf-8', newline='\n')
    for name in ['test_pipeline.py', 'test_inventario.py', 'test_plots.py']:
        p = ROOT / name
        s = p.read_text(encoding='utf-8').replace('TemporaryDirectory()', 'TemporaryDirectory(dir=Path.cwd())')
        if name == 'test_pipeline.py':
            s = re.sub(r'v4(?!1)', 'v41', s)
        p.write_text(s, encoding='utf-8', newline='\n')
    for p in ROOT.iterdir():
        if p.is_file() and p.name != 'SHA256SUMS':
            s = p.read_text(encoding='utf-8').replace('\r\n', '\n')
            p.write_bytes((s.rstrip('\n') + '\n').encode('utf-8'))
    files = sorted(p for p in ROOT.iterdir() if p.is_file() and p.name != 'SHA256SUMS')
    (ROOT/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in files), encoding='utf-8', newline='\n')
    target = ROOT.parents[1] / 'outputs' / (ROOT.name+'.zip')
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.iterdir()):
            if p.is_file():
                info = zipfile.ZipInfo(ROOT.name+'/'+p.name, date_time=(2026,10,13,0,0,0))
                info.external_attr = (0o100755 if p.suffix in ['.sh','.slurm'] else 0o100644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info,p.read_bytes())
    print(target, hashlib.sha256(target.read_bytes()).hexdigest())

if __name__ == '__main__': main()
