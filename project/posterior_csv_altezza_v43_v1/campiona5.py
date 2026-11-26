#!/usr/bin/env python3
"""Campionamento con la ricetta della Demo 2 dal posterior addestrato di un braccio.

1. Bersaglio: statistiche reali ricalcolate dal relativo estrattore (originale/v4.3),
   trasformate con lo scaler SALVATO del braccio.
2. Controllo del supporto (vicino piu' prossimo nel train standardizzato, soglia P99 leave-one-out)
   e percentile di ciascuna statistica nel train. Il campionamento procede anche fuori supporto,
   ma l'esito e' etichettato "fuori supporto" (regola dichiarata in JOB_ALTEZZA.json).
3. 4000 proposte dentro il cubo [0,1]^28 (reiezione, mai clipping), ordinate per log q decrescente;
   si tengono le prime 20 (stesso schema di inferer.sample_from_posterior con oversample 200).
4. Ritorno alle unita' fisiche con i limiti del prior. Uscita: sampling/samples_physical.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import contratto5 as c5
import feature_contract as fc
import json_safe
import nsf_training
import support_gate


def validate_densities(lp, expected):
    lp = np.asarray(lp)
    if lp.shape != (expected,) or not np.isfinite(lp).all():
        raise ValueError('Densita non finite o di forma inattesa; nessun candidato esportato')


def target_vector(features_csv, names):
    row = pd.read_csv(features_csv).iloc[0]
    raw = np.asarray([float(row[n]) for n in names], float)
    return raw


def sample(model_dir, staged, features_csv, out, n_keep=20, oversample=200, seed=1, batch=4000):
    import torch
    model_dir, out = Path(model_dir), Path(out); out.mkdir(parents=True, exist_ok=True)
    report = json.loads((model_dir / 'training_report.json').read_text())
    names = report['features']; scaler = report['standardizer']
    raw = target_vector(features_csv, names)
    record = {'features': dict(zip(names, raw.tolist())), 'arm': report['arm'],
              'analysis_contract': c5.MEASUREMENT_CONTRACT}
    if not (np.isfinite(raw).all() and fc.valid_mask(raw[None, :], names)[0]):
        record['state'] = 'target_not_conditionable'
        json_safe.write_json(out / 'sampling_outcome.json', record); return record
    z = fc.standardize(fc.transform(raw[None, :], names), scaler['mean'], scaler['std'])
    with np.load(Path(staged) / 'train.npz') as tr:
        idx = [c5.FEATURES_5.index(n) for n in names]
        train_raw = np.asarray(tr['features'])[:, idx]
    train_z = fc.standardize(fc.transform(train_raw, names), scaler['mean'], scaler['std'])
    rng = np.random.default_rng(seed)
    pool = train_z if len(train_z) <= 20000 else train_z[rng.choice(len(train_z), 20000, replace=False)]
    gate = support_gate.evaluate(z, pool)
    pct = {n: float((train_raw[:, i] < raw[i]).mean() * 100) for i, n in enumerate(names)}
    record.update(support=gate, train_percentile=pct, support_pool_rows=int(len(pool)),
                  standardized_target=z[0].tolist())
    if gate.get('state') not in ('supported', 'not_supported'):
        raise RuntimeError('Supporto non valutabile: ' + str(gate))
    estimator = nsf_training.load_estimator(model_dir)
    estimator.eval(); torch.manual_seed(seed)
    ctx = torch.as_tensor(z, dtype=torch.float32)
    need = n_keep * oversample; kept = []; drawn = 0
    with torch.no_grad():
        while sum(len(k) for k in kept) < need:
            s = estimator.sample(batch, context=ctx)
            s = s.reshape(-1, fc.THETA_DIM).cpu().numpy()
            drawn += len(s)
            if s.ndim != 2 or s.shape[1] != fc.THETA_DIM or not np.isfinite(s).all():
                raise RuntimeError('Proposte non finite o con dimensione inattesa')
            inside = s[((s >= 0) & (s <= 1)).all(axis=1)]
            kept.append(inside)
            if drawn > 2_000_000:
                raise RuntimeError('Accettazione nel cubo troppo bassa: ' + str(sum(len(k) for k in kept)) + '/' + str(drawn))
        props = np.vstack(kept)[:need]
        th = torch.as_tensor(props, dtype=torch.float32)
        lp = estimator.log_prob(th, context=ctx.expand(len(th), -1)).cpu().numpy()
    validate_densities(lp, len(props))
    order = np.argsort(-lp, kind='stable')[:n_keep]
    unit = json.loads((model_dir / 'transform.json').read_text())['theta_unit_cube']
    lo, hi = np.asarray(unit['low']), np.asarray(unit['high'])
    # Tutte le proposte accettate nel cubo, nell'ordine di estrazione: campione del posterior
    # (troncato al prior) per i confronti 4 vs 5 statistiche. Non sono i 20 simulati.
    np.savez_compressed(out / 'posterior_samples.npz', unit=props.astype(np.float32),
                        physical=(props * (hi - lo) + lo).astype(np.float32),
                        log_prob=lp.astype(np.float32), names=np.asarray(fc.THETA_NAMES))
    phys = props[order] * (hi - lo) + lo
    if (phys.shape != (n_keep, fc.THETA_DIM) or not np.isfinite(phys).all() or
            (phys < lo).any() or (phys > hi).any()):
        raise RuntimeError('Parametri fisici fuori supporto o non finiti')
    frame = pd.DataFrame(phys, columns=fc.THETA_NAMES)
    frame.insert(0, 'infer.log_prob', lp[order]); frame.insert(0, 'inference.type', 'nsf_%s_prune_%d' % (report['arm'], oversample))
    frame.to_csv(out / 'samples_physical.csv', index=False)
    record.update(state='sampled', proposals_in_box=int(need), proposals_drawn=int(drawn),
                  in_box_fraction=float(sum(len(k) for k in kept) / drawn), kept=n_keep, oversample=oversample,
                  selection='prime %d proposte per log q decrescente (ricetta Demo 2)' % n_keep,
                  out_of_support_label=gate.get('state') != 'supported')
    json_safe.write_json(out / 'sampling_report.json', record)
    json_safe.write_json(out / 'sampling_outcome.json', {'state': 'sampled', 'support': gate.get('state')})
    return record


def main(argv=None):
    p = argparse.ArgumentParser()
    for k in ('model', 'staged', 'features_csv', 'out'):
        p.add_argument('--' + k.replace('_', '-'), required=True)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args(argv)
    r = sample(a.model, a.staged, a.features_csv, a.out, seed=a.seed)
    print(json.dumps({k: r.get(k) for k in ('state', 'train_percentile')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
