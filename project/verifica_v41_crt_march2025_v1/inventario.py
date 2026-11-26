"""Inventario in sola lettura di cartelle SpiQ, ZIP e file .h5; esclusioni per hash.

Una registrazione SpiQ e' una cartella con meta.toml e SPK/spk_*.txt. Gli ZIP vengono
letti e le sole registrazioni SpiQ contenute vengono estratte in una copia nella cartella
del job. I nomi di file/cartelle sono riportati come testo, mai come etichette biologiche.
"""
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path, PurePosixPath

EMPTY_SHA = hashlib.sha256(b'').hexdigest()
SKIP_DIR_PATTERNS = [r'^rilevatore_rete_utsa', r'^validazione_burst_utsa', r'^automea_utsa', r'^inventario',
                     r'^verifica_esterna', r'_pkg_', r'^round', r'^posterior', r'^ppc', r'^nsf', r'^multiseed',
                     r'^controlli_burst', r'^esplorazione', r'^ricerca', r'^tesi_automind$', r'^matplotlib_cache$',
                     r'^__pycache__$', r'^\.', r'^__MACOSX$', r'^npz$', r'^LFP$']
MAX_ZIP_UNCOMPRESSED = 5 * 1024 ** 3
MAX_DEPTH = 8


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def skip_dir(name):
    return any(re.search(p, name) for p in SKIP_DIR_PATTERNS)


def is_spiq_dir(path):
    path = Path(path)
    return (path / 'meta.toml').is_file() and (path / 'SPK').is_dir() and any((path / 'SPK').glob('spk_*.txt'))


def walk(roots, out_dir):
    """Cartelle SpiQ, ZIP, .h5 e cartelle saltate sotto le radici (senza seguire link)."""
    found = dict(spiq=[], zips=[], h5=[], skipped=[])
    out_dir = Path(out_dir).resolve()
    for root in roots:
        root = Path(root).resolve()
        if root.is_file() and root.suffix.lower() == '.zip':
            found['zips'].append(dict(path=str(root), size=root.stat().st_size, sha256=sha256_file(root)))
            continue
        if not root.is_dir():
            found['skipped'].append(dict(path=str(root), reason='radice inesistente'))
            continue
        for current, dirs, files in os.walk(root, followlinks=False):
            cur = Path(current)
            if cur == out_dir or out_dir in cur.parents:
                dirs[:] = []
                continue
            depth = len(cur.relative_to(root).parts)
            if is_spiq_dir(cur):
                found['spiq'].append(dict(path=str(cur), root=str(root), origin='cartella',
                                          group=cur.relative_to(root).parts[0] if depth else root.name))
                dirs[:] = []
                continue
            keep = []
            for d in sorted(dirs):
                if skip_dir(d):
                    found['skipped'].append(dict(path=str(cur / d), reason='cartella di output/pacchetto/cache'))
                elif depth + 1 > MAX_DEPTH:
                    found['skipped'].append(dict(path=str(cur / d), reason='profondita massima'))
                else:
                    keep.append(d)
            dirs[:] = keep
            for f in sorted(files):
                p = cur / f
                low = f.lower()
                if low.endswith('.zip') and not f.startswith('._'):
                    found['zips'].append(dict(path=str(p), size=p.stat().st_size))
                elif low.endswith('.h5'):
                    found['h5'].append(dict(path=str(p), size=p.stat().st_size))
    for k in found:
        found[k].sort(key=lambda x: x['path'])
    return found


def zip_recordings(zpath):
    """Prefissi di cartella che nello ZIP contengono meta.toml e SPK/spk_*.txt."""
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if '__MACOSX' not in n and not PurePosixPath(n).name.startswith('._')]
        total = sum(i.file_size for i in z.infolist())
        nested = [n for n in names if n.lower().endswith('.zip')]
        h5 = [n for n in names if n.lower().endswith('.h5')]
    metas = {str(PurePosixPath(n).parent) for n in names if PurePosixPath(n).name == 'meta.toml'}
    recs = []
    for m in sorted(metas):
        prefix = '' if m == '.' else m + '/'
        if any(n.startswith(prefix + 'SPK/spk_') and n.endswith('.txt') for n in names):
            recs.append(prefix)
    return dict(recordings=recs, members=len(names), uncompressed=total, nested_zips=nested, h5=h5)


def extract_recording(zpath, prefix, target):
    """Estrae meta.toml e SPK/spk_*.txt di una registrazione, con protezione dei percorsi."""
    target = Path(target).resolve()
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            n = info.filename
            if not n.startswith(prefix) or info.is_dir():
                continue
            rel = n[len(prefix):]
            if not (rel == 'meta.toml' or (rel.startswith('SPK/spk_') and rel.endswith('.txt') and rel.count('/') == 1)):
                continue
            dest = (target / rel).resolve()
            if target not in dest.parents:
                raise ValueError('percorso fuori cartella nello ZIP: ' + n)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, dest.open('wb') as out:
                out.write(src.read())
    return target


def expand_zips(found, out_dir):
    """Aggiunge a found['spiq'] le registrazioni estratte dagli ZIP; aggiorna i dettagli ZIP."""
    for z in found['zips']:
        try:
            info = zip_recordings(z['path'])
        except (zipfile.BadZipFile, OSError) as e:
            z.update(error='ZIP illeggibile: %s' % e)
            continue
        z.update(info)
        if info['uncompressed'] > MAX_ZIP_UNCOMPRESSED:
            z['error'] = 'oltre il limite di estrazione (5 GB)'
            continue
        zid = Path(z['path']).stem + '_' + hashlib.sha256(z['path'].encode()).hexdigest()[:8]
        for prefix in info['recordings']:
            name = PurePosixPath(prefix.rstrip('/')).name if prefix else Path(z['path']).stem
            target = Path(out_dir) / zid / (prefix.rstrip('/') or name)
            try:
                extract_recording(z['path'], prefix, target)
                found['spiq'].append(dict(path=str(target), root=z['path'], origin='zip', zip_member=prefix,
                                          group=Path(z['path']).name))
            except (ValueError, OSError, zipfile.BadZipFile) as e:
                found['spiq'].append(dict(path=str(target), root=z['path'], origin='zip', zip_member=prefix,
                                          group=Path(z['path']).name, error=str(e)))
    return found


def fingerprint(folder):
    folder = Path(folder)
    spk = {p.name: sha256_file(p) for p in sorted((folder / 'SPK').glob('spk_*.txt'))}
    return dict(meta=sha256_file(folder / 'meta.toml'), spk=spk)


def dev_fingerprints(source_job_dir):
    """SHA degli SPK delle registrazioni di sviluppo, dagli input.json del job 144846."""
    out = {}
    for p in sorted(Path(source_job_dir).glob('recordings/*/input.json')):
        info = json.loads(p.read_text())
        stem = Path(info['folder']).name
        out[stem] = {k.replace('\\', '/'): v for k, v in info['source_hashes'].items() if 'SPK/' in k.replace('\\', '/')}
    return out


def classify(records, dev):
    """Aggiunge a ogni registrazione stato di sviluppo/duplicato. Non legge gli spike."""
    dev_shas = {}
    for stem, hashes in dev.items():
        for sha in hashes.values():
            if sha != EMPTY_SHA:
                dev_shas.setdefault(sha, set()).add(stem)
    seen = {}
    for r in records:
        if r.get('error'):
            r['status'] = 'escluso'
            r['reason'] = 'estrazione: ' + r['error']
            continue
        try:
            fp = fingerprint(r['path'])
        except OSError as e:
            r['status'], r['reason'] = 'escluso', 'lettura file: %s' % e
            continue
        r['meta_sha256'] = fp['meta']
        r['n_spk_files'] = len(fp['spk'])
        shas = [s for s in fp['spk'].values() if s != EMPTY_SHA]
        key = tuple(sorted(fp['spk'].values()))
        r['content_id'] = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        stem = Path(r['path']).name
        stem = stem[:-4] if stem.endswith('.dat') else stem
        common = sorted({d for s in shas for d in dev_shas.get(s, ())})
        if common:
            r['status'], r['reason'] = 'escluso', 'sviluppo v4: SPK in comune con ' + ', '.join(common)
        elif stem in {k[:-4] if k.endswith('.dat') else k for k in dev}:
            r['status'], r['reason'] = 'escluso', 'stesso nome di una registrazione di sviluppo (contenuto diverso)'
        elif not shas:
            r['status'], r['reason'] = 'escluso', 'tutti gli SPK vuoti'
        elif key in seen:
            r['status'], r['reason'] = 'escluso', 'duplicato di ' + seen[key]
        else:
            seen[key] = r['path']
            r['status'] = 'candidato'
    return records
