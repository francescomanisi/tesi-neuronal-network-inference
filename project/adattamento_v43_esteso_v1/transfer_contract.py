"""Accesso al checkpoint ufficiale e al suo preprocessing esatto, senza rifit dello scaler."""
from copy import deepcopy
import hashlib
from pathlib import Path
import pickle
from types import SimpleNamespace
import numpy as np
import classic_inference
import feature_contract as fc
import native_core as core
import nsf_builder
import official_control as oc


def net_of(posterior):
    for name in ('posterior_estimator', 'net', '_neural_net'):
        net = getattr(posterior, name, None)
        if net is not None and callable(getattr(net, 'log_prob', None)) and callable(getattr(net, 'sample', None)):
            return net
    raise ValueError('Rete del checkpoint non accessibile: nessuna ricostruzione sostitutiva')


def fingerprint(net):
    return classic_inference.network_fingerprint(SimpleNamespace(posterior_estimator=net))


def validate_transforms(transforms):
    if list(transforms) != list(fc.FEATURES_4):
        raise ValueError('Ordine delle quattro feature ufficiali differente')
    for name, (bounds, log_flag) in transforms.items():
        spec = fc.TRANSFORMS[name]
        if list(bounds) != [spec['lower'], spec['upper']] or bool(log_flag) != (spec['kind'] == 'log10'):
            raise ValueError('Trasformazione diversa per ' + name)


def load_source(path, sha256, physical_bounds):
    posterior, observed = oc.load_official(path, sha256)
    oc.validate_official(posterior)
    validate_transforms(posterior.x_bounds_and_transforms)
    bounds = oc.theta_minmax(oc.physical_prior(posterior))
    if bounds.shape != physical_bounds.shape or not np.allclose(bounds, physical_bounds, rtol=1e-6, atol=1e-9):
        raise ValueError('Prior fisico del checkpoint non corrispondente')
    prior = getattr(posterior, 'prior', None)
    base = getattr(prior, 'base_dist', prior)
    low = np.asarray(getattr(base, 'low', []), dtype=float)
    high = np.asarray(getattr(base, 'high', []), dtype=float)
    if low.shape != (28,) or high.shape != (28,) or not np.array_equal(low, np.zeros(28)) or not np.array_equal(high, np.ones(28)):
        raise ValueError('Coordinate della densita non verificate nel cubo [0,1]^28')
    net = net_of(posterior)
    summary = nsf_builder.summarize_flow(net)
    nsf_builder.assert_flow_contract(summary, 4, nsf_builder.architecture_plan(4))
    return posterior, {'file_sha256': observed, 'network': fingerprint(net),
                       'feature_order': list(fc.FEATURES_4), 'unit_cube_verified': True}


def apply_scaler(raw, names, scaler, transforms, torch):
    if list(names) != list(fc.FEATURES_4):
        raise ValueError('Il fine tuning e limitato alle quattro coordinate ufficiali')
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 4 or not fc.valid_mask(raw, names).all():
        raise ValueError('Feature non valide prima del preprocessing ufficiale')
    validate_transforms(transforms)
    transformed = np.vstack([oc.apply_official_transform(row, transforms, names) for row in raw])
    with torch.no_grad():
        result = scaler(torch.as_tensor(transformed, dtype=torch.float32))
    values = np.asarray(result.detach().cpu().numpy(), dtype=float)
    if values.shape != raw.shape or not np.isfinite(values).all():
        raise ValueError('Scaler ufficiale: forma o valori inattesi')
    return values


def save_scaler(folder, posterior, source_sha):
    folder = Path(folder)
    meta_path = folder / 'external_scaler_meta.json'
    if meta_path.is_file():
        metadata = core.read(meta_path)
        if metadata['source_checkpoint_sha256'] != source_sha:
            raise ValueError('Scaler di un altro checkpoint')
        core.check(folder / metadata['file'], metadata['sha256'])
        return pickle.loads((folder / metadata['file']).read_bytes()), metadata
    scaler = deepcopy(posterior.x_standardizing_func)
    if hasattr(scaler, 'cpu'):
        scaler.cpu()
    if hasattr(scaler, 'eval'):
        scaler.eval()
    path = folder / 'external_scaler.pickle'
    path.write_bytes(pickle.dumps(scaler, protocol=pickle.HIGHEST_PROTOCOL))
    metadata = {'kind': 'official_saved_callable', 'file': path.name, 'sha256': core.sha(path),
                    'fit_source': 'published checkpoint, unchanged; not refit on pilot or real data',
                    'source_checkpoint_sha256': source_sha,
                    'transforms': deepcopy(posterior.x_bounds_and_transforms)}
    import json_safe
    json_safe.write_json(meta_path, metadata)
    return scaler, metadata


def apply_saved_scaler(folder, metadata, raw, names, torch):
    if metadata.get('kind') != 'official_saved_callable' or metadata.get('file') != 'external_scaler.pickle':
        raise ValueError('Contratto dello scaler non riconosciuto')
    path = Path(folder) / metadata['file']
    core.check(path, metadata['sha256'])
    scaler = pickle.loads(path.read_bytes())
    return apply_scaler(raw, names, scaler, metadata['transforms'], torch)


def clear_caches(net):
    for module in net.modules():
        for name in ('cache', '_cache'):
            cache = getattr(module, name, None)
            if callable(getattr(cache, 'invalidate', None)):
                cache.invalidate()


def clone_source(posterior):
    source = net_of(posterior)
    clone = deepcopy(source).cpu()
    clear_caches(clone)
    if clone is source or fingerprint(clone) != fingerprint(source):
        raise ValueError('La copia iniziale della rete non e identica')
    for left, right in zip(source.parameters(), clone.parameters()):
        if left.data_ptr() == right.data_ptr():
            raise ValueError('Pesi condivisi con il checkpoint: aggiornamento vietato')
    return clone


def compare_architecture(fresh, official):
    """Struttura e costanti del flow, non solo il numero di ingressi."""
    def structure(net):
        modules = []
        for name, module in net.named_modules():
            attrs = {k: getattr(module, k) for k in ('num_bins', 'tail_bound', 'tails', 'min_bin_width',
                     'min_bin_height', 'min_derivative', 'features', 'eps')
                     if isinstance(getattr(module, k, None), (int, float, str, bool))}
            modules.append((name, type(module).__name__, attrs))
        shapes = {n: tuple(v.shape) for n, v in net.state_dict().items()}
        masks = {n: np.asarray(v.detach().cpu()).tolist() for n, v in net.named_buffers()
                 if any(part in n for part in ('identity_features', 'transform_features', 'mask'))}
        return {'modules': modules, 'state_shapes': shapes, 'fixed_masks': masks}
    left, right = structure(fresh), structure(official)
    if left != right:
        raise ValueError('L architettura fresh non coincide con la rete ufficiale: verificare versione e costanti')
    return {'same_structure_and_constants': True, 'modules_checked': len(left['modules']),
            'state_tensors_checked': len(left['state_shapes'])}


def technical_probe(spec, cfg):
    """Vero contratto torch/sbi/checkpoint, prima di riaprire1024raw; nessun training."""
    import torch
    import prior_guard
    pi = spec['inputs']['prior']
    prior, _, _ = prior_guard.load_prior(pi['path'], pi['sha256'])
    bounds = prior_guard.validate_prior(prior)['minmax']
    source = spec['inputs']['posterior']
    posterior, report = load_source(source['path'], source['sha256'], bounds)
    path = Path(cfg['raw_cohort']['staged']) / 'train.npz'
    core.check(path, cfg['raw_cohort']['staged_pins']['train.npz'])
    with np.load(path, allow_pickle=False) as z:
        raw = np.asarray(z['features'][:8, :4], float)
        theta = np.asarray(z['theta'][:8], float)
    context = apply_scaler(raw, fc.FEATURES_4, posterior.x_standardizing_func,
                           posterior.x_bounds_and_transforms, torch)
    unit = (theta-bounds[:,0])/(bounds[:,1]-bounds[:,0])
    th = torch.as_tensor(unit, dtype=torch.float32)
    xx = torch.as_tensor(context, dtype=torch.float32)
    clone = clone_source(posterior)
    clone.eval()
    with torch.no_grad():
        a = net_of(posterior).log_prob(th, context=xx)
        b = clone.log_prob(th, context=xx)
    if not bool(torch.isfinite(a).all()) or not torch.allclose(a,b,rtol=1e-5,atol=1e-5):
        raise ValueError('La copia del checkpoint non riproduce le densita originali')
    torch.manual_seed(202610219)
    builder, _ = nsf_builder.build_posterior_nn(nsf_builder.architecture_plan(4), torch_module=torch)
    fresh = builder(th, xx)
    report.update(compare_architecture(fresh, net_of(posterior)))
    if fingerprint(net_of(posterior)) != report['network']:
        raise ValueError('La verifica tecnica ha modificato la rete sorgente')
    core.check(source['path'], source['sha256'])
    report.update(probe_rows=len(raw), cloned_log_density_matches=True, training_performed=False)
    return report
