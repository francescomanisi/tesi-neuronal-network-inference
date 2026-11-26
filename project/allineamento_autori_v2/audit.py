"""Read-only inventory of scientific configuration; never train or simulate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile
import time


def checkpoint(out, result):
    temp = out / 'audit.tmp'
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(out / 'audit.json')


def candidates(base, repo, result):
    """Only named scientific locations. Never walk the experiment output tree."""
    roots = [(base, 0), (base/'demo2_data', 3),
             (base/'discovered_posterior_samples', 3),
             (repo/'datasets', 4), (repo/'configs', 4), (repo/'config', 4)]
    result['search_scope'] = [{'path': str(p), 'max_depth': d} for p, d in roots]
    result['missing_optional_roots'] = []
    budget = 5000
    deadline = time.monotonic() + 60
    for root, maxdepth in roots:
        if not root.is_dir() or root.is_symlink():
            result['missing_optional_roots'].append(str(root))
            continue
        stack = [(root, 0)]
        while stack:
            folder, depth = stack.pop()
            with os.scandir(folder) as entries:
                for entry in entries:
                    budget -= 1
                    if budget < 0 or time.monotonic() > deadline:
                        result['errors'].append('Search truncated by entry/time budget; not an exhaustive absence finding')
                        return
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if depth < maxdepth and not entry.name.startswith('.') and entry.name not in {'__pycache__', 'node_modules', 'env_automind'}:
                            stack.append((Path(entry.path), depth+1))
                    elif entry.is_file(follow_symlinks=False):
                        yield Path(entry.path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def summarize(value, depth=0):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value if not isinstance(value, str) else value[:20000]
    if depth > 5:
        return str(type(value))
    if isinstance(value, dict):
        return {str(k): summarize(v, depth+1) for k, v in list(value.items())[:200]}
    if isinstance(value, (list, tuple)):
        return [summarize(v, depth+1) for v in value[:200]]
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    if hasattr(value, 'shape'):
        return {'shape': list(value.shape), 'values': str(value)[:20000]}
    return repr(value)[:20000]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--phase', choices=['scan', 'posterior', 'prior', 'params', 'runtime'], required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    result = {'purpose': 'Recover author configuration, not a training/PPC run',
              'training_authorized_to_start': False, 'files': [], 'archives': [], 'errors': []}
    result['phase'] = a.phase
    result['complete'] = False
    checkpoint(a.out, result)
    # Only scientific configuration names, never arbitrary home/config directories.
    if a.phase == 'scan':
        for path in candidates(a.base, a.repo, result):
                name = path.name
                if path.is_symlink():
                    continue
                low = name.lower()
                try:
                    if path.suffix.lower() in {'.yaml', '.yml'} or (path.suffix.lower() in {'.json', '.txt'} and any(s in low for s in ['algorithm', 'hyperparam', 'training_config', 'inference_config'])):
                        if path.stat().st_size <= 200000:
                            result['files'].append({'path': str(path), 'sha256': digest(path), 'content': path.read_text(errors='replace')})
                    if low.endswith('.zip') and any(s in low for s in ['organoid', 'synthetic', 'mouse', 'dgm']):
                        with zipfile.ZipFile(path) as z:
                            configs = []
                            for info in z.infolist():
                                if info.filename.lower().endswith(('.yaml', '.yml')) and info.file_size <= 200000:
                                    configs.append({'member': info.filename, 'content': z.read(info).decode(errors='replace')})
                            result['archives'].append({'path': str(path), 'members': z.namelist()[:2000], 'configs': configs})
                except Exception as e:
                    result['errors'].append(str(path) + ': ' + str(e))
                checkpoint(a.out, result)
    # These are the already-used author artifacts, not newly discovered pickles.
    for name in ['5065886_posterior.pickle', '5065886_prior.pickle', '5065886_MK1_params_dict_analysis_updated.pickle']:
        selected = {'posterior': '5065886_posterior.pickle', 'prior': '5065886_prior.pickle', 'params': '5065886_MK1_params_dict_analysis_updated.pickle'}
        if selected.get(a.phase) != name:
            continue
        path = a.base / 'demo2_data' / name
        result['current_operation'] = 'hash_before: ' + str(path)
        checkpoint(a.out, result)
        if not path.is_file():
            result['errors'].append('Missing official artifact: ' + str(path))
            continue
        before = digest(path)
        item = {'path': str(path), 'sha256_before': before}
        result['files'].append(item)
        result['current_operation'] = 'imports_and_pickle: ' + str(path)
        checkpoint(a.out, result)
        try:
            import brian2
            from automind.sim import b2_interface, runners
            from automind.utils import analysis_utils, data_utils, dist_utils
            import pickle
            with path.open('rb') as f:
                obj = pickle.load(f)
            item['type'] = str(type(obj))
            if isinstance(obj, dict):
                item['metadata'] = summarize(obj)
            else:
                item['attribute_names'] = sorted(vars(obj))
                keys = ['names', 'as_dict', 'b2_units', 'x_bounds_and_transforms', 'x_standardizing_func', 'cfg', 'config', 'cfg_algorithm', 'hyperparameters']
                item['metadata'] = {k: summarize(getattr(obj, k)) for k in keys if hasattr(obj, k)}
                for key in ['posterior_estimator', '_neural_net', 'net']:
                    if hasattr(obj, key):
                        item[key] = str(getattr(obj, key))[:80000]
        except Exception as e:
            item['load_error'] = type(e).__name__ + ': ' + str(e)
            result['errors'].append(name + ': ' + item['load_error'])
        result['current_operation'] = 'hash_after: ' + str(path)
        checkpoint(a.out, result)
        item['sha256_after'] = digest(path)
        if item['sha256_after'] != before:
            result['errors'].append('INPUT CHANGED: ' + str(path))
    try:
        if a.phase != 'runtime':
            raise StopIteration
        import brian2
        from automind.sim import b2_interface, runners
        from automind.utils import analysis_utils, data_utils, dist_utils
        import inspect
        from automind.inference import trainers
        import sbi
        from sbi.utils import get_nn_models
        result['runtime'] = {'sbi': sbi.__version__, 'trainer_path': inspect.getfile(trainers), 'train_NPE_source': inspect.getsource(trainers.train_NPE), 'posterior_nn_signature': str(inspect.signature(get_nn_models.posterior_nn))}
    except StopIteration:
        pass
    except Exception as e:
        result['errors'].append('Training API inspection: ' + str(e))
    result['complete'] = True
    checkpoint(a.out, result)
    (a.out / 'LEGGIMI.txt').write_text('Questo e un audit, non un nuovo training. Nessuna simulazione o immagine attesa.\nConfrontare le configurazioni recuperate con la ricetta degli autori prima di addestrare a sei feature.\nNon interpretare la presenza di una configurazione come prova della sua associazione al checkpoint.\nErrori rilevati: ' + str(len(result['errors'])) + '\n', encoding='utf-8')
    return 1 if result['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
