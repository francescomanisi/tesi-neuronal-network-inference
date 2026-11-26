#!/usr/bin/env python3
"""Two unchanged controls and two detector-specific adaptations, official scaler.

Stessa coorte, split, architettura e ricetta per fresh/fine tuning. Tutti i pesi
sono aggiornabili nella copia. Il modello iniziale compete nella validation;
il controllo ufficiale fa zero epoche. Il file sorgente non e mai riscritto.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time
import traceback

import numpy as np

import contratto5 as c5
import feature_contract as fc
import nsf_builder
import nsf_training
import prior_guard
import sbi_env
import transfer_contract as transfer
import native_core as core

DEFAULTS = {'seed': 202610201, 'batch_size': 128, 'learning_rate': 1e-4, 'max_epochs': 200,
            'patience': 30, 'eval_chunk': 4096, 'grad_clip': 5.0, 'threads': 8}


class TrainingError(RuntimeError):
    pass


def _json(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, default=str) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def load_splits(staged, features):
    index = [c5.FEATURES_5.index(n) for n in features]
    splits = {}
    for name in ('train', 'validation', 'test'):
        with np.load(Path(staged) / (name + '.npz')) as z:
            splits[name] = {'theta': np.asarray(z['theta']), 'features': np.asarray(z['features'])[:, index],
                            'row_id': np.asarray(z['row_id']),
                            'weights': np.asarray(z['weights'],float) if 'weights' in z else np.ones(len(z['row_id']))}
        if not (np.isfinite(splits[name]['weights']).all() and (splits[name]['weights']>0).all()):
            raise TrainingError('Invalid sampling weights')
        if splits[name]['theta'].shape[0] < (300 if name == 'train' else 50):
            raise TrainingError('Split troppo piccolo: ' + name)
    return splits


def mean_nll(net, theta, x, torch, chunk, weights=None):
    net.eval(); total = 0.0; denominator = 0.0
    with torch.no_grad():
        for s in range(0, len(theta), chunk):
            v = net.log_prob(theta[s:s + chunk], context=x[s:s + chunk])
            if not bool(torch.isfinite(v).all()):
                raise TrainingError('Log-verosimiglianza non finita in valutazione')
            w = None if weights is None else weights[s:s + chunk]
            total += float(v.sum() if w is None else (v*w).sum())
            denominator += len(v) if w is None else float(w.sum())
    return -total / max(1e-30, denominator)


def data_fingerprints(splits):
    """Hash dei dati, indipendente dai timestamp ZIP del contenitore NPZ."""
    result = {}
    for split, block in splits.items():
        h = hashlib.sha256()
        for key in ('theta', 'features', 'row_id', 'weights'):
            values = np.ascontiguousarray(block[key])
            h.update(key.encode()); h.update(str(values.dtype).encode())
            h.update(str(values.shape).encode()); h.update(values.tobytes())
        result[split] = h.hexdigest()
    return result


def train(staged, out, arm, prior_path, prior_sha256, config=None, deadline=None):
    config = {**DEFAULTS, **(config or {})}
    features = c5.ARMS[arm]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    splits = load_splits(staged, features)
    prior, observed, matched = prior_guard.load_prior(prior_path, prior_sha256, require_match=True)
    if not matched:
        raise TrainingError('Hash del prior non corrispondente')
    minmax = prior_guard.validate_prior(prior)['minmax']
    support = prior_guard.check_support(prior, np.vstack([b['theta'] for b in splits.values()]))
    if not support['all_inside']:
        raise TrainingError('Righe fuori dal supporto del prior')
    modules = sbi_env.require_sbi(); torch = modules['torch']
    torch.set_num_threads(int(config['threads'])); torch.manual_seed(int(config['seed']))
    np.random.seed(int(config['seed'])); random.seed(int(config['seed']))
    source = json.loads((Path(__file__).parent/'PROTOCOLLO.json').read_text())['inputs']['posterior']
    official, source_report = transfer.load_source(source['path'], source['sha256'], minmax)
    scaler_fn, scaler = transfer.save_scaler(out, official, source['sha256'])
    x = {n: transfer.apply_scaler(b['features'], features, scaler_fn, scaler['transforms'], torch)
         for n, b in splits.items()}
    for n, b in splits.items():
        original_context = transfer.apply_scaler(b['features'], features, official.x_standardizing_func,
                                                official.x_bounds_and_transforms, torch)
        if not np.array_equal(x[n], original_context):
            raise TrainingError('Lo scaler salvato non riproduce quello ufficiale')
    unit = {n: (b['theta'] - minmax[:, 0]) / (minmax[:, 1] - minmax[:, 0]) for n, b in splits.items()}
    th = {n: torch.as_tensor(v, dtype=torch.float32) for n, v in unit.items()}
    xx = {n: torch.as_tensor(v, dtype=torch.float32) for n, v in x.items()}
    ww = {n: torch.as_tensor(b['weights']/b['weights'].mean(), dtype=torch.float32) for n,b in splits.items()}
    _json(out / 'transform.json', {'arm': arm, 'feature_order': features,
                                   'kinds': {n: fc.TRANSFORMS[n]['kind'] for n in features},
                                   'domain': {n: {k: fc.TRANSFORMS[n][k] for k in ('lower', 'upper')} for n in features},
                                   **scaler, 'theta_unit_cube': {'low': minmax[:, 0].tolist(), 'high': minmax[:, 1].tolist()},
                                   'rows': {n: int(len(b['theta'])) for n, b in splits.items()},
                                   'row_id_sha256': {n: hashlib.sha256(np.ascontiguousarray(b['row_id']).tobytes()).hexdigest()
                                                     for n, b in splits.items()}})
    plan = nsf_builder.architecture_plan(len(features))
    net = transfer.clone_source(official)
    builder_record = {'initialization': 'exact copy of released weights, no architecture reconstruction'}
    initial_fingerprint = transfer.fingerprint(net)
    if not c5.is_control(arm):
        for parameter in net.parameters():
            parameter.requires_grad_(True)
    summary = nsf_builder.summarize_flow(net)
    nsf_builder.assert_flow_contract(summary, len(features), plan)
    opt = torch.optim.Adam(net.parameters(), lr=float(config['learning_rate']))
    provenance = {'arm': arm, 'features': features, 'config': config, 'prior': observed,
                  'staged_data_sha256': data_fingerprints(splits), 'official_source':source_report, 'scaler':scaler}
    _json(out / 'fit_identity.json', provenance)
    checkpoint = out / 'checkpoint.pt'
    initial_val = mean_nll(net, th['validation'], xx['validation'], torch, int(config['eval_chunk']), ww['validation'])
    initial_test = mean_nll(net, th['test'], xx['test'], torch, int(config['eval_chunk']), ww['test'])
    history, best, best_state, bad, stopped_by = [], initial_val, copy.deepcopy(net.state_dict()), 0, 'max_epochs'
    epochs_limit = 0 if c5.is_control(arm) else int(config['max_epochs'])
    if c5.is_control(arm):
        stopped_by = 'official_unchanged' 
    if checkpoint.is_file():
        # Solo il checkpoint locale prodotto da questo run, identita verificata sotto.
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['identity'] != provenance:
            raise TrainingError('Checkpoint di un altro dataset/configurazione')
        net.load_state_dict(saved['net']); opt.load_state_dict(saved['optimizer'])
        history, best, best_state, bad = saved['history'], saved['best'], saved['best_state'], saved['bad']
        torch.set_rng_state(saved['torch_rng']); np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
    stopped = {'value': False}
    if __name__ == '__main__':
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stopped.update(value=True))
    def interrupted():
        return stopped['value'] or (deadline is not None and time.time() >= deadline)

    n = len(th['train']); bs = int(config['batch_size'])
    for epoch in range(len(history), epochs_limit):
        if interrupted():
            raise TrainingError('Training interrotto: checkpoint ultima epoca completa conservato; non convergente')
        if best is not None and bad >= int(config['patience']):
            stopped_by = 'patience'; break
        net.train(); order = torch.randperm(n); total = 0.0
        t0 = time.time()
        for s in range(0, n, bs):
            if interrupted():
                raise TrainingError('Epoca incompleta; ripresa dall ultimo checkpoint completo')
            rows = order[s:s + bs]
            opt.zero_grad()
            loss = -(net.log_prob(th['train'][rows], context=xx['train'][rows])*ww['train'][rows]).mean()
            if not bool(torch.isfinite(loss)):
                raise TrainingError('Perdita non finita')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), float(config['grad_clip']), error_if_nonfinite=True)
            opt.step(); total += float(loss.detach()) * len(rows)
        val = mean_nll(net, th['validation'], xx['validation'], torch, int(config['eval_chunk']), ww['validation'])
        history.append({'epoch': epoch, 'train_nll': total / n, 'validation_nll': val, 'seconds': time.time() - t0})
        if best is None or val < best:
            best, best_state, bad = val, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
        tmp_checkpoint = checkpoint.with_suffix('.tmp')
        torch.save({'identity': provenance, 'net': net.state_dict(), 'optimizer': opt.state_dict(),
                    'history': history, 'best': best, 'best_state': best_state, 'bad': bad,
                    'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
                    'python_rng': random.getstate()}, tmp_checkpoint)
        os.replace(tmp_checkpoint, checkpoint)
        _json(out / 'progress.json', {'arm': arm, 'epoch': epoch, 'best_validation_nll': best, 'bad_epochs': bad,
                                      'last': history[-1]})
    if best_state is None:
        raise TrainingError('Nessuna epoca completata')
    net.load_state_dict(best_state); transfer.clear_caches(net); net.eval()
    test = mean_nll(net, th['test'], xx['test'], torch, int(config['eval_chunk']), ww['test'])
    final_fingerprint = transfer.fingerprint(net)
    if c5.is_control(arm) and final_fingerprint != source_report['network']:
        raise TrainingError('Pesi del controllo cambiati')
    if transfer.fingerprint(transfer.net_of(official)) != source_report['network']:
        raise TrainingError('Oggetto sorgente modificato durante il fitting')
    core.check(source['path'],source['sha256'])
    meta = {'name': 'nsf_' + arm, 'arm': arm, 'features': features, 'n_features': len(features),
            'theta_order': fc.THETA_NAMES, 'standardizer': scaler, 'seed': int(config['seed']),
            'training': {'optimizer': 'Adam', **{k: config[k] for k in ('learning_rate', 'batch_size', 'max_epochs', 'patience', 'grad_clip')},
                         'epochs_completed': len(history), 'stopped_by': stopped_by, 'sbi_train_called': False},
            'metrics': {'best_validation_nll': best, 'test_nll': test, 'initial_validation_nll': initial_val,
                        'initial_test_nll': initial_test, 'validation_improved_over_initial': best < initial_val, 'curve': history},
            'architecture': {'plan': plan, 'builder': builder_record,
                             'net': {k: v for k, v in summary.items() if k != 'repr_excerpt'}},
            'implementation': 'progetto (non autori AutoMIND)', 'official_source':source_report,
            'initialization':'official weights',
            'weighting':'inverse design inclusion probability; normalized mean1 per split; no weight fitting to targets',
            'effective_sample_sizes':{n:float(b['weights'].sum()**2/(b['weights']**2).sum()) for n,b in splits.items()},
            'pretraining_extractor':'originale AutoMIND',
            'adaptation_extractor':None if c5.is_control(arm) else c5.METHOD[arm],
            'evaluation_extractor':c5.METHOD[arm],
            'initial_fingerprint':initial_fingerprint,'final_fingerprint':final_fingerprint,
            'weights_changed':final_fingerprint != initial_fingerprint,
            'heldout_scope':'excluded from this adaptation; possible overlap with released pretraining, not global independent calibration'}
    from sbi.inference import SNPE
    posterior = SNPE(prior=nsf_training.unit_prior(torch), density_estimator='nsf',
                     show_progress_bars=False).build_posterior(density_estimator=net)
    nsf_training.save_model(out, {'posterior': posterior, 'density_estimator': net, 'prior_physical': prior,
                                  'prior_unit': nsf_training.unit_prior(torch), **meta,
                                  'unit_cube': {'low': minmax[:, 0].tolist(), 'high': minmax[:, 1].tolist()}}, torch)
    _json(out / 'training_report.json', meta)
    paths = [out/n for n in ('training_report.json','transform.json','density_estimator.pickle',
                              'density_estimator_state.pt','posterior.pickle','model.json','fit_identity.json',
                              'external_scaler.pickle','external_scaler_meta.json')]
    _json(out/'fit_complete.json', {'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                                  'training_complete': True, 'stopped_by': stopped_by})
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([h['epoch'] for h in history], [h['train_nll'] for h in history], label='train')
        ax.plot([h['epoch'] for h in history], [h['validation_nll'] for h in history], label='validation')
        ax.set_xlabel('epoca'); ax.set_ylabel('NLL media'); ax.set_title('Addestramento ' + arm); ax.legend()
        fig.tight_layout(); fig.savefig(out / 'learning_curve.png', dpi=120); plt.close(fig)
    except Exception:
        pass
    return meta


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--staged', required=True); p.add_argument('--out', required=True)
    p.add_argument('--arm', required=True, choices=sorted(c5.ARMS))
    p.add_argument('--prior', required=True); p.add_argument('--prior-sha256', required=True)
    p.add_argument('--deadline', type=float, default=None); p.add_argument('--threads', type=int, default=8)
    p.add_argument('--learning-rate',type=float,default=DEFAULTS['learning_rate'])
    p.add_argument('--batch-size',type=int,default=DEFAULTS['batch_size'])
    p.add_argument('--patience',type=int,default=DEFAULTS['patience'])
    p.add_argument('--max-epochs', type=int, default=DEFAULTS['max_epochs'])
    a = p.parse_args(argv)
    try:
        meta = train(a.staged, a.out, a.arm, a.prior, a.prior_sha256,
                     {'threads': a.threads, 'max_epochs': a.max_epochs, 'learning_rate':a.learning_rate,
                      'batch_size':a.batch_size,'patience':a.patience}, a.deadline)
    except Exception:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / 'training_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    print(json.dumps({'arm': a.arm, 'best_validation_nll': meta['metrics']['best_validation_nll'],
                      'epochs': meta['training']['epochs_completed']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
