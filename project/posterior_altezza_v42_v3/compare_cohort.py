"""Riuso in sola lettura di TUTTE le 1024 righe; nuova estrazione e split comuni."""
from collections import Counter
from pathlib import Path
import pickle
import traceback
import numpy as np
import cohort_task
import compare_extract
import contratto5 as c5
import feature_contract as fc
import json_safe
import native_core as core
import observation


def prepare(output, cfg):
    source = cfg['raw_cohort']
    root = Path(source['run'])
    for name, digest in source['pins'].items():
        core.check(root / name, digest)
    pool = {}
    for split, digest in source['staged_pins'].items():
        path = Path(source['staged']) / split
        core.check(path, digest)
        with np.load(path, allow_pickle=False) as z:
            for i, rid in enumerate(z['row_id']):
                rid = int(rid)
                if rid in pool:
                    raise core.TrialError('Row ID duplicato nel pool')
                pool[rid] = {'theta': z['theta'][i].tolist(), 'split': Path(split).stem,
                             'random_seed': int(z['random_seed'][i]),
                             'batch_seed': int(z['batch_seed'][i])}
    selection = core.read(root / 'cohort/selection.json')
    chosen = selection['chosen']
    if len(chosen) != source['expected_rows'] or len({r['row_id'] for r in chosen}) != len(chosen):
        raise core.TrialError('Coorte sorgente diversa dalle 1024 righe fissate')
    reuse_root = Path(selection['band_runs']['b_run']['simulations_dir']).resolve()
    allowed = Path(cfg['base']).resolve()
    if not reuse_root.is_relative_to(allowed):
        raise core.TrialError('Riuso fuori dalla base autorizzata')
    plan = []
    for row in chosen:
        task = row['task']
        if task != 'riga_%07d' % int(row['row_id']):
            raise core.TrialError('Nome task inatteso')
        expected = pool[int(row['row_id'])]
        original = root / 'cohort' / task
        observed = core.read(original / 'identity.json')
        if observed is None:
            raise core.TrialError('Identita del raw mancante: ' + str(original))
        if (not np.array_equal(observed['theta'], expected['theta']) or
                any(observed[k] != expected[k] or row[k] != expected[k]
                    for k in ('split', 'random_seed', 'batch_seed')) or
                fc.split_of(expected['theta']) != expected['split'] or
                int(observed['row_id']) != int(row['row_id'])):
            raise core.TrialError('Identita non corrispondente al pool fissato: ' + task)
        mode = observed['mode']
        if mode == 'reuse':
            raw = (reuse_root / task / 'simulation_raw.pickle').resolve()
            inp = (reuse_root / task / 'params_input.pickle').resolve()
            if Path(observed['raw_path']).resolve() != raw or Path(observed['params_path']).resolve() != inp:
                raise core.TrialError('Percorso di riuso non corrispondente: ' + task)
        elif mode == 'new':
            raw, inp = original / 'simulation_raw.pickle', original / 'params_input.pickle'
        else:
            raise core.TrialError('Modalita sorgente non riconosciuta')
        # Hash rilevati all'inizio di questa prova, non spacciati per hash storici.
        item = {'task': task, 'identity': dict(expected, row_id=int(row['row_id']), mode='reuse'),
                'raw': core.check(raw), 'params': core.check(inp),
                'source_identity': core.check(original / 'identity.json'), 'historical_mode': mode}
        folder = Path(output) / 'remeasured' / task
        folder.mkdir(parents=True, exist_ok=True)
        json_safe.write_json(folder / 'identity.json', item['identity'])
        plan.append(item)
    previous = core.read(Path(output) / 'raw_plan.json')
    if previous is not None and previous != plan:
        raise core.TrialError('I raw o le identita sono cambiati rispetto alla prima esecuzione: ripresa vietata')
    json_safe.write_json(Path(output) / 'raw_plan.json', plan)
    return plan


def worker(output, task, spec):
    import prior_guard
    from automind.utils import data_utils
    folder = Path(output) / 'remeasured' / task
    try:
        item = next(r for r in core.read(Path(output) / 'raw_plan.json') if r['task'] == task)
        for key in ('raw', 'params', 'source_identity'):
            core.check(item[key]['path'], item[key]['sha256'])
        prior_file = spec['inputs']['prior']
        prior, _, _ = prior_guard.load_prior(prior_file['path'], prior_file['sha256'])
        options = spec['inputs']['mk1_options']
        core.check(options['path'], options['sha256'])
        template = pickle.loads(Path(options['path']).read_bytes())
        expected = cohort_task.build_params(item['identity'], template, prior, data_utils)
        saved = pickle.loads(Path(item['params']['path']).read_bytes())
        spikes, duration, returned, excluded = observation.parse_simulation_raw(item['raw']['path'])
        ident = cohort_task.identity_report(expected, saved, returned)
        json_safe.write_json(folder / 'identity_report.json', ident)
        if not ident['ok']:
            raise core.TrialError('Identita fisica del raw non verificata')
        if excluded:
            if excluded != 'early_stopped':
                raise core.TrialError('Raw non valido: ' + excluded)
            record = {'state': excluded, 'identity_ok': True, 'measurements': {}}
        else:
            units = spikes.get('exc_spikes')
            if not isinstance(units, dict) or not units:
                raise core.TrialError('Unita native exc assenti')
            measurements = compare_extract.measure_both(list(units.values()), 25000., duration,
                                                        template, folder, options['path'])
            record = {'state': 'measured', 'identity_ok': True, 'measurements': measurements}
        for key in ('raw', 'params', 'source_identity'):
            core.check(item[key]['path'], item[key]['sha256'])
        json_safe.write_json(folder / 'result.json', record)
        return 0
    except Exception:
        json_safe.write_json(folder / 'result.json', {'state': 'technical_failure', 'reason': traceback.format_exc()})
        traceback.print_exc()
        return 3


def stage(output, plan, minimum):
    output = Path(output)
    accepted, census = [], []
    split_members = {}
    for item in plan:
        rec = core.read(output / 'remeasured' / item['task'] / 'result.json', {})
        row = {'task': item['task'], 'row_id': item['identity']['row_id'], 'state': rec.get('state', 'missing'),
               'split': item['identity']['split'], 'included': False}
        if rec.get('state') not in ('measured', 'early_stopped') or rec.get('identity_ok') is not True:
            row['technical'] = True
        else:
            m = rec.get('measurements', {})
            for method in ('originale', 'v42'):
                row[method] = m.get(method, {}).get('state', rec['state'])
                row[method + '_events'] = m.get(method, {}).get('detected')
                row[method + '_valid5'] = m.get(method, {}).get('valid5')
            if m.get('v42', {}).get('valid5') is not True:
                row['exclusion_reason'] = ('early_stopped' if rec['state'] == 'early_stopped'
                                           else 'v42_five_features_or_three_peaks_not_valid')
            if m.get('v42', {}).get('valid5') is True:
                # Ricontrollo numerico indipendente dai flag serializzati.
                for method in ('v42',):
                    vals = [[m[method]['features'][n] for n in c5.FEATURES_5]]
                    if not fc.valid_mask(vals, c5.FEATURES_5)[0]:
                        raise core.TrialError('Flag valid5 incoerente')
                row['included'] = True
                accepted.append((item, m))
        census.append(row)
    from report5 import write_csv
    write_csv(output / 'CENSIMENTO_TRAINING.csv', census)
    counts = Counter(item['identity']['split'] for item, _ in accepted)
    report = {'source_rows': len(plan), 'accepted_common': len(accepted), 'splits': dict(counts),
              'technical_failures': sum(bool(r.get('technical')) for r in census),
              'source_selection': '1024 fixed prefix from pool already screened by original six-feature QC; not unconditional prior',
              'inclusion': 'identity and complete duration; valid five features and >=3 v42 anchors; original valid5 NOT required',
              'native_observation': 'all recorded exc units; rate on common 25kHz sample format; no MEA60',
              'source_rows_are_not_training_quality_or_accuracy': True}
    json_safe.write_json(output / 'staged/stage_report.json', report)
    if report['technical_failures']:
        raise core.TrialError('File mancanti/guasti nel riuso: vedere CENSIMENTO_TRAINING.csv; nessun fit parziale')
    if any(counts[s] < n for s, n in minimum.items()):
        raise core.TrialError('Coorte comune troppo piccola per il pilota: ' + str(dict(counts)))
    for split in minimum:
        group = [(item, m) for item, m in accepted if item['identity']['split'] == split]
        ids = np.asarray([i['identity']['row_id'] for i, _ in group], dtype=np.int64)
        theta = np.asarray([i['identity']['theta'] for i, _ in group], dtype=float)
        split_members[split] = {fc.group_key(t) for t in theta}
        for method in ('v42',):
            dest = output / 'staged' / method
            dest.mkdir(parents=True, exist_ok=True)
            features = np.asarray([[m[method]['features'][n] for n in c5.FEATURES_5] for _, m in group], float)
            np.savez_compressed(dest / (split + '.npz'), row_id=ids, theta=theta, features=features)
            report.setdefault('height_quantiles', {})[split] = {
                'probabilities': [0., .1, .5, .9, 1.],
                'values': np.quantile(features[:, -1], [0., .1, .5, .9, 1.]).tolist(),
                'role': 'diagnostic only; scaler fitted on train in trainer5'}
    if any(split_members[a] & split_members[b] for a, b in
           (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise core.TrialError('Leakage di circuito fra split')
    json_safe.write_json(output / 'staged/stage_report.json', report)
    return output / 'staged'
