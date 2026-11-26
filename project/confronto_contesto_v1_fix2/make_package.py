"""Reproducible flat-on-disk, single-folder-in-ZIP delivery."""
from pathlib import Path
import hashlib
import zipfile
from verifica_pacchetto import verify


def build(root, destination):
    root=Path(root);destination=Path(destination)
    files=sorted(p for p in root.iterdir() if p.is_file() and p.name!='SHA256SUMS')
    manifest=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in files)
    (root/'SHA256SUMS').write_text(manifest,encoding='ascii',newline='\n')
    verify(root)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.iterdir()):
            if not p.is_file():continue
            info=zipfile.ZipInfo(root.name+'/'+p.name,date_time=(2026,10,21,12,0,0))
            info.create_system=3
            info.external_attr=((0o100755 if p.suffix in ('.sh','.slurm') else 0o100644)<<16)
            z.writestr(info,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
        for n in z.namelist():
            assert z.read(n)==(root/Path(n).name).read_bytes()
    digest=hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(destination.suffix+'.sha256').write_text(digest+'  '+destination.name+'\n',encoding='ascii')
    print(str(destination.resolve()))
    print('SHA256 '+digest)
    return destination


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    build(root,root.parents[1]/'outputs'/f'{root.name}.zip')
