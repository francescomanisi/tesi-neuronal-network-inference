"""Shared identity, atomic artifacts, source validation and OS-held run locks."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))
from core import canonical, digest, identity, physical, prior_unit, write_json
from features import NAMES, transform


class AlreadyRunningError(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def hash_value(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def save_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


@contextmanager
def lock(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        f.seek(0, os.SEEK_END)
        if f.tell() == 0:
            f.write(b'0'); f.flush()
        f.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise AlreadyRunningError('Run gia in esecuzione; nessun risultato modificato') from exc
        try:
            yield
        finally:
            if os.name == 'nt':
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def valid(features, j):
    flag = {6: 15, 7: 16, **{i: 17 for i in range(8, 15)}}.get(j)
    return flag is None or features[flag] > 0


def check_features(features):
    v = np.asarray(features)
    if v.ndim != 2 or v.shape[1] != 18 or not np.isfinite(v).all() or (v < 0).any():
        raise ValueError('Statistiche invalide')
    if not np.isin(v[:, 15:18], [0, 1]).all():
        raise ValueError('Indicatori di disponibilita invalidi')
    if not np.equal(v[:, 3:5], np.floor(v[:, 3:5])).all():
        raise ValueError('Conteggi non interi')
    if not np.array_equal(v[:, 15], (v[:, 3] >= 2).astype(float)) or not np.array_equal(v[:, 16], (v[:, 3] >= 3).astype(float)) or not np.array_equal(v[:, 17], (v[:, 3] >= 1).astype(float)):
        raise ValueError('Conteggi e disponibilita non coerenti')


def load_source(folder):
    import torch
    folder = Path(folder)
    dm = read(folder / 'data_manifest.json')
    ck = torch.load(folder / 'posterior.pt', weights_only=True, map_location='cpu')
    with np.load(folder / 'dataset.npz', allow_pickle=False) as z:
        d = {k: z[k].copy() for k in ['theta', 'unit', 'features', 'split', 'seed']}
    c = ck['config']; n = dm['n']
    if n != 1024 or dm['status'] != 'complete' or dm['identity'] != identity(c) or ck['identity'] != identity(c) or canonical(dm['config']) != canonical(c):
        raise ValueError('Richiesto il run originale completo da 1024 circuiti e stesso engine')
    if dm['feature_names'] != NAMES or ck['feature_names'] != NAMES or list(c['free']) != ['w_exc', 'w_inh', 'tau_STD', 'g_SFA']:
        raise ValueError('Contratto parametri/statistiche cambiato')
    if d['unit'].shape != (n, 4) or d['theta'].shape != (n, 4) or d['split'].shape != (n,) or d['seed'].shape != (n,):
        raise ValueError('Dimensioni del dataset invalide')
    if not np.isfinite(d['unit']).all() or not np.isfinite(d['theta']).all() or np.any(d['unit'] <= 0) or np.any(d['unit'] >= 1):
        raise ValueError('Parametri fuori supporto')
    check_features(d['features'])
    np.testing.assert_allclose(d['theta'], physical(c, d['unit']), rtol=1e-13, atol=1e-13)
    expected_u = prior_unit(c, n, np.random.default_rng(c['dataset_seed']))
    np.testing.assert_array_equal(d['unit'], expected_u, err_msg='Prior originale non riprodotto')
    expected_seed = np.random.default_rng(c['dataset_seed'] + 2).integers(1, 2**31, size=n)
    expected_split = np.random.default_rng(c['dataset_seed'] + 1).choice(['train', 'validation', 'test'], n, p=[.7, .15, .15])
    np.testing.assert_array_equal(d['seed'], expected_seed)
    np.testing.assert_array_equal(d['split'], expected_split)
    if len(np.unique(d['seed'])) != n:
        raise ValueError('Semi originali duplicati')
    for split, key, count in [('train', 'training_ids', 713), ('validation', 'validation_ids', 163), ('test', 'test_ids', 148)]:
        ids = np.flatnonzero(d['split'] == split)
        np.testing.assert_array_equal(ck[key], ids)
        if len(ids) != count:
            raise ValueError('Split originale inatteso')
    x = transform(d['features'][ck['training_ids']]); std = x.std(0); std[std < 1e-5] = 1
    np.testing.assert_allclose(ck['mean'], x.mean(0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ck['std'], std, rtol=1e-12, atol=1e-12)
    training = read(folder / 'training.json')
    if training['n_train'] != 713 or training['n_validation'] != 163 or training['n_test'] != 148:
        raise ValueError('Manifesto del training originale incoerente')
    from posterior import flow_for
    net = flow_for(c); net.load_state_dict(ck['state'])
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError('Pesi originali non finiti')
    return c, d, ck


def input_bundle(folder):
    folder = Path(folder).resolve(); m = read(folder / 'INPUT_MANIFEST.json')
    for name, sha in m['files'].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or digest(path) != sha:
            raise ValueError('Input congelato cambiato: ' + name)
    c, d, ck = load_source(folder)
    design = read(folder / 'design.json')
    if design['engine_identity'] != identity(c):
        raise ValueError('Identita fisica del piano cambiata')
    return c, d, ck, design, m


def code_signature(input_manifest):
    manifest = read(ROOT / 'MANIFEST_SHA256.json')
    for name, sha in manifest['files'].items():
        p = (ROOT / name).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or digest(p) != sha:
            raise ValueError('Codice cambiato dopo il freeze: ' + name)
    return hash_value(dict(inputs=input_manifest, code=manifest))


def compiler_evidence(out):
    """Reject stale/tampered executables and preserve their build provenance."""
    import shutil
    buildfile=ROOT/'engine/bin/build.json'
    evidence=read(buildfile)
    for name,sha in evidence['source_hashes'].items():
        source=(ROOT/'engine/source'/name).resolve()
        if not source.is_relative_to((ROOT/'engine/source').resolve()) or digest(source)!=sha:
            raise ValueError('Sorgente del compilato cambiato: '+name)
    for command in evidence['commands']:
        executable=Path(command['command'][command['command'].index('-o')+1]).name
        if digest(ROOT/'engine/bin'/executable)!=command['sha256']:
            raise ValueError('Eseguibile compilato modificato: '+executable)
    shutil.copy2(buildfile,Path(out)/'compiler_build.json')
    return evidence
