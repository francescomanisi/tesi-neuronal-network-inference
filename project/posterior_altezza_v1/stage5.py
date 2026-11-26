#!/usr/bin/env python3
"""Staging dalla tabella di training degli autori: stesso QC del pool NSF + altezza valida.

Le righe accettate devono superare il QC del pool NSF (102.526 righe nel run precedente:
early stop falso, 200.1 s, almeno 3 burst, 28 parametri finiti, 6 feature nel dominio) e in
piu' avere un'altezza media dei picchi finita e > 0. Le righe con altezza non valida sono
escluse da ENTRAMBI i bracci e contate a parte. Split per hash di theta (contratto congelato).
Il target non viene letto qui.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import contratto5 as c5
import feature_contract as fc
import table_io

REASONS = ['early_stopped_true', 'early_stop_unknown', 'duration_not_exact', 'bursts_below_min',
           'theta_nonfinite', 'feature_nonfinite', 'feature_out_of_domain', 'height_invalid_only']
META = ['params_settings.batch_seed', 'params_settings.random_seed', 'params_settings.sim_time',
        'params_analysis.early_stopped', 'burst_num']


class StageError(ValueError):
    pass


def _json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def qc_chunk(chunk):
    """Maschere di QC per un blocco di tabella. Restituisce (accettate, motivi, theta, feature)."""
    for column in [c for c in fc.THETA_NAMES + c5.STAGE_FEATURES + META if c != 'params_analysis.early_stopped']:
        chunk[column] = pd.to_numeric(chunk[column], errors='coerce')
    early, not_early = table_io.bool_state(chunk['params_analysis.early_stopped'])
    duration = chunk['params_settings.sim_time'].to_numpy(float)
    duration_ok = np.isfinite(duration) & np.isclose(duration, fc.DURATION_S, rtol=0, atol=fc.DURATION_ATOL)
    bursts = chunk['burst_num'].to_numpy(float)
    theta = chunk[fc.THETA_NAMES].to_numpy(float)
    six = chunk[list(fc.FEATURES_6)].to_numpy(float)
    height = chunk[c5.HEIGHT].to_numpy(float)
    theta_finite = np.isfinite(theta).all(axis=1)
    six_finite = np.isfinite(six).all(axis=1)
    domain_ok = fc.valid_mask(np.where(np.isfinite(six), six, 1.0), fc.FEATURES_6) | ~six_finite
    pool_ok = (not_early & duration_ok & theta_finite & six_finite & domain_ok &
               np.isfinite(bursts) & (bursts >= fc.MIN_BURSTS))
    height_ok = np.isfinite(height) & (height > c5.HEIGHT_SPEC['lower'])
    fails = {'early_stopped_true': early, 'early_stop_unknown': ~(early | not_early),
             'duration_not_exact': ~duration_ok,
             'bursts_below_min': ~(np.isfinite(bursts) & (bursts >= fc.MIN_BURSTS)),
             'theta_nonfinite': ~theta_finite, 'feature_nonfinite': ~six_finite,
             'feature_out_of_domain': ~domain_ok, 'height_invalid_only': pool_ok & ~height_ok}
    features = np.column_stack([chunk[n].to_numpy(float) for n in c5.FEATURES_5])
    return pool_ok & height_ok, pool_ok, fails, theta, features


def stage(zip_path, member, out_dir, progress=None):
    zip_path, out_dir = Path(zip_path).resolve(), Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise StageError('Directory di staging gia popolata: ' + str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    header, sep = table_io.read_header(zip_path, member)
    columns = fc.THETA_NAMES + c5.STAGE_FEATURES + META
    missing = [c for c in columns if c not in header]
    if missing:
        raise StageError('Colonne assenti nella tabella degli autori: ' + ', '.join(missing))
    buckets = {n: {'theta': [], 'features': [], 'row_id': []} for n in ('train', 'validation', 'test')}
    counts = {'rows_total': 0, 'pool_accepted': 0, 'rows_accepted': 0, **{r: 0 for r in REASONS}}
    heights = []
    with table_io.table_stream(zip_path, member) as stream:
        for chunk in pd.read_csv(stream, sep=sep, usecols=columns, chunksize=table_io.CHUNK, low_memory=False):
            start = counts['rows_total']
            row_id = np.arange(start, start + len(chunk), dtype=np.int64) + 1
            counts['rows_total'] += len(chunk)
            accepted, pool_ok, fails, theta, features = qc_chunk(chunk)
            for reason, mask in fails.items():
                counts[reason] += int(mask.sum())
            counts['pool_accepted'] += int(pool_ok.sum())
            for row in np.flatnonzero(accepted):
                split = fc.split_of(theta[row])
                buckets[split]['theta'].append(theta[row])
                buckets[split]['features'].append(features[row])
                buckets[split]['row_id'].append(int(row_id[row]))
                heights.append(float(features[row, -1]))
            counts['rows_accepted'] += int(accepted.sum())
            if progress:
                progress(counts['rows_total'], counts['rows_accepted'])
    splits = {}
    for name, b in buckets.items():
        theta = np.vstack(b['theta']) if b['theta'] else np.zeros((0, fc.THETA_DIM))
        feats = np.vstack(b['features']) if b['features'] else np.zeros((0, len(c5.FEATURES_5)))
        np.savez_compressed(out_dir / (name + '.npz'), theta=theta, features=feats,
                            row_id=np.asarray(b['row_id'], dtype=np.int64))
        splits[name] = {'rows': int(theta.shape[0]),
                        'theta_sha256': hashlib.sha256(np.ascontiguousarray(theta).tobytes()).hexdigest()}
    h = np.asarray(heights)
    report = {'source_zip': str(zip_path), 'member': member, 'counts': counts, 'splits': splits,
              'feature_order': c5.FEATURES_5,
              'height_quantiles': {str(q): float(np.percentile(h, q)) for q in (0, 1, 5, 25, 50, 75, 95, 99, 100)} if len(h) else None,
              'qc': 'pool NSF (6 feature nel dominio, >=3 burst, 200.1 s, early stop falso) + altezza finita > 0',
              'height_invalid_excluded_from_both_arms': True, 'target_used': False}
    _json(out_dir / 'stage_report.json', report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--zip', required=True, type=Path); p.add_argument('--member', required=True)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args(argv)
    r = stage(a.zip, a.member, a.out, lambda n, k: print('righe', n, 'accettate', k, flush=True) if n % 200000 == 0 else None)
    print(json.dumps(r['counts'], indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
