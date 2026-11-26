#!/usr/bin/env python3
"""Small local evidence tool over an EXISTING trusted AutoMIND training report archive.

It does NOT simulate, train, run inference or touch any scientific code. It reads the
required regular tar members directly (tarfile), never extracts to disk and never
unpickles. It recomputes the six frozen screening errors for the SAVED shortlist
candidates only, cross-checks them against the saved worst errors and writes a small
evidence bundle into a NEW output directory.

Meaning: exploratory normalized screening errors, NOT z scores, probabilities,
biological equivalence or a model-impossibility proof. The full burst waveform is not
tested here.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tarfile

REPORT_ROOT = 'report_training_originale'
REQUIRED = [
    REPORT_ROOT + '/target_training_protocol.json',
    REPORT_ROOT + '/training_candidates.json',
    REPORT_ROOT + '/joint_results.json',
    REPORT_ROOT + '/protocol.json',
    REPORT_ROOT + '/run_status.json',
    REPORT_ROOT + '/provenance/analysis_settings_comparison.json',
]
MAX_MEMBER_BYTES = 20 * 1024 * 1024
ERROR_TOL = 1e-6

FEATURES = ['interval', 'width', 'offset', 'cv',
            'burst_mean_fr_mean', 'burst_numsubpeaks_mean']
LOG_FEATURES = ('interval', 'width', 'offset')
TIMING = ('interval', 'width', 'offset', 'cv')
MORPH = ('burst_mean_fr_mean', 'burst_numsubpeaks_mean')
COLUMN = {
    'interval': 'burst_interval_mean',
    'width': 'burst_width_mean',
    'offset': 'burst_offset_time_mean',
    'cv': 'burst_interval_cv',
    'burst_mean_fr_mean': 'burst_mean_fr_mean',
    'burst_numsubpeaks_mean': 'burst_numsubpeaks_mean',
}
LIMIT_KEYS = ('timing_ratio', 'cv_abs', 'mean_fr_ratio_abs', 'subpeaks_abs')
OK_STATES = {'completed_for_review', 'completed', 'complete'}
FAIL_STATES = {'failed', 'failed_input_changed', 'started'}


class ReportError(ValueError):
    """Rejected input: absent/invalid/duplicate members, bad values or score mismatch."""


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReportError('valore non numerico in ' + where)
    number = float(value)
    if not math.isfinite(number):
        raise ReportError('valore non finito in ' + where)
    return number


def _alias(mapping, feature, where):
    for key in (feature, COLUMN[feature]):
        if key in mapping:
            return mapping[key]
    raise ReportError('feature mancante (%s) in %s' % (feature, where))


def _index_required(tf):
    found = {}
    for member in tf.getmembers():
        if member.name in REQUIRED:
            if member.name in found:
                raise ReportError('membro richiesto duplicato: ' + member.name)
            found[member.name] = member
    for name in REQUIRED:
        if name not in found:
            raise ReportError('membro richiesto assente: ' + name)
        member = found[name]
        if not member.isfile():
            raise ReportError('membro richiesto non regolare: ' + name)
        if member.size > MAX_MEMBER_BYTES:
            raise ReportError('membro oltre il limite di %d byte: %s' % (MAX_MEMBER_BYTES, name))
    return found


def _read_json(tf, member):
    stream = tf.extractfile(member)
    data = stream.read(MAX_MEMBER_BYTES + 1)
    if len(data) > MAX_MEMBER_BYTES:
        raise ReportError('membro oltre il limite: ' + member.name)
    try:
        return json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ReportError('JSON non valido in %s: %s' % (member.name, exc))


def _saved_fields(ttp):
    verified = ttp.get('training_configuration_provenance_verified', False)
    if not isinstance(verified, bool):
        raise ReportError('training_configuration_provenance_verified non booleano')
    return verified


def _targets(ttp):
    if not isinstance(ttp, dict):
        raise ReportError('target_training_protocol.json non e un oggetto')
    source = ttp.get('target') if isinstance(ttp.get('target'), dict) else ttp
    targets = {}
    for feature in FEATURES:
        value = _number(_alias(source, feature, 'target'), 'target ' + feature)
        if feature in LOG_FEATURES:
            if value <= 0:
                raise ReportError('target %s deve essere >0' % feature)
        elif value < 0:
            raise ReportError('target %s deve essere >=0' % feature)
        targets[feature] = value
    return targets


def _limits(protocol):
    if not isinstance(protocol, dict):
        raise ReportError('protocol.json non e un oggetto')
    source = protocol.get('limits') if isinstance(protocol.get('limits'), dict) else protocol
    limits = {}
    for key in LIMIT_KEYS:
        limits[key] = _number(source.get(key), 'limite ' + key)
    if limits['timing_ratio'] <= 1:
        raise ReportError('timing_ratio deve essere >1')
    for key in ('cv_abs', 'mean_fr_ratio_abs', 'subpeaks_abs'):
        if limits[key] <= 0:
            raise ReportError('%s deve essere >0' % key)
    factors_source = protocol.get('factors') if isinstance(protocol.get('factors'), dict) else protocol
    factors = {}
    for name in ('strict', 'primary', 'lenient'):
        factors[name] = _number(factors_source.get(name), 'fattore ' + name)
        if factors[name] <= 0:
            raise ReportError('fattore %s deve essere >0' % name)
    return limits, factors


def _feature_error(feature, value, target, limits):
    if feature in LOG_FEATURES:
        return abs(math.log(value / target)) / math.log(limits['timing_ratio'])
    if feature == 'cv':
        return abs(value - target) / limits['cv_abs']
    if feature == 'burst_mean_fr_mean':
        return abs(value - target) / limits['mean_fr_ratio_abs']
    return abs(value - target) / limits['subpeaks_abs']


def _run_complete(status):
    if not isinstance(status, dict):
        raise ReportError('run_status.json non e un oggetto')
    state = status.get('state')
    if isinstance(state, str) and state.lower() in FAIL_STATES:
        return False
    if status.get('exit_code') not in (None, 0):
        return False
    changed = status.get('changed_inputs')
    if changed:
        return False
    if status.get('exception') or status.get('error'):
        return False
    if isinstance(state, str) and state.lower() in OK_STATES:
        return True
    if status.get('success') is True or status.get('completed') is True:
        return True
    return False


def _candidate_row_id(candidate):
    for key in ('_data_row', 'row_id', 'id'):
        if key in candidate:
            value = candidate[key]
            if isinstance(value, bool):
                raise ReportError('row id non valido')
            try:
                return int(value)
            except (TypeError, ValueError):
                raise ReportError('row id non valido')
    raise ReportError('candidato senza row id')


def _selected_by(candidate):
    value = candidate.get('selected_by', [])
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ReportError('selected_by non valido')
    return [str(item) for item in value]


def _candidate_scores(candidate, targets, limits, factors):
    row_id = _candidate_row_id(candidate)
    values = {}
    errors = {}
    signed = {}
    for feature in FEATURES:
        where = 'candidato %d feature %s' % (row_id, feature)
        value = _number(candidate.get(COLUMN[feature], candidate.get(feature)), where)
        if feature in LOG_FEATURES:
            if value <= 0:
                raise ReportError('%s deve essere >0' % where)
        elif value < 0:
            raise ReportError('%s deve essere >=0' % where)
        values[feature] = value
        signed[feature] = value - targets[feature]
        errors[feature] = _feature_error(feature, value, targets[feature], limits)
    worst_joint = max(errors.values())
    worst_timing = max(errors[name] for name in TIMING)
    saved_timing = _number(candidate.get('worst_timing_error'), 'worst_timing_error %d' % row_id)
    if not math.isclose(worst_timing, saved_timing, rel_tol=ERROR_TOL, abs_tol=ERROR_TOL):
        raise ReportError('worst_timing_error incompatibile per la riga %d' % row_id)
    saved_joint = candidate.get('worst_joint_error')
    if saved_joint is not None:
        saved_joint = _number(saved_joint, 'worst_joint_error %d' % row_id)
        if not math.isclose(worst_joint, saved_joint, rel_tol=ERROR_TOL, abs_tol=ERROR_TOL):
            raise ReportError('worst_joint_error incompatibile per la riga %d' % row_id)
    passes = {
        name: [feature for feature in FEATURES if errors[feature] <= factors[name]]
        for name in ('strict', 'primary', 'lenient')
    }
    failures = {
        name: [feature for feature in FEATURES if errors[feature] > factors[name]]
        for name in ('strict', 'primary', 'lenient')
    }
    return {
        'row_id': row_id,
        'selected_by': _selected_by(candidate),
        'batch_seed': candidate.get('params_settings.batch_seed', candidate.get('batch_seed')),
        'random_seed': candidate.get('params_settings.random_seed', candidate.get('random_seed')),
        'values': values,
        'targets': targets,
        'signed_difference': signed,
        'errors': errors,
        'passes': passes,
        'failures': failures,
        'worst_joint_error': worst_joint,
        'worst_timing_error': worst_timing,
    }


def _counts(joint):
    counts = joint.get('counts') if isinstance(joint, dict) else None
    if not isinstance(counts, dict):
        raise ReportError('joint_results.json privo di counts')
    out = {}
    for key in ('rows', 'temporal_eligible', 'morph_invalid_or_missing', 'joint_eligible'):
        out[key] = int(_number(counts.get(key), 'counts.' + key))
    return out


def _rank(rows, key):
    return sorted(rows, key=lambda row: (row[key], row['row_id']))


def _brief(row):
    return {
        'row_id': row['row_id'],
        'selected_by': row['selected_by'],
        'batch_seed': row['batch_seed'],
        'random_seed': row['random_seed'],
        'worst_joint_error': row['worst_joint_error'],
        'worst_timing_error': row['worst_timing_error'],
        'failed_primary': row['failures']['primary'],
        'failed_lenient': row['failures']['lenient'],
    }


def generate_report(report_path, output_dir):
    if not os.path.isfile(report_path):
        raise ReportError('archivio report assente: ' + report_path)
    if os.path.exists(output_dir):
        raise ReportError('la directory di output esiste gia: ' + output_dir)
    before = sha256_file(report_path)
    with tarfile.open(report_path, 'r:gz') as tf:
        members = _index_required(tf)
        ttp = _read_json(tf, members[REQUIRED[0]])
        candidates = _read_json(tf, members[REQUIRED[1]])
        joint = _read_json(tf, members[REQUIRED[2]])
        protocol = _read_json(tf, members[REQUIRED[3]])
        status = _read_json(tf, members[REQUIRED[4]])
        comparison = _read_json(tf, members[REQUIRED[5]])

    if not _run_complete(status):
        raise ReportError('esecuzione sorgente non completata: rifiutata')
    if not isinstance(candidates, list):
        raise ReportError('training_candidates.json deve essere una lista')
    if not isinstance(comparison, dict):
        raise ReportError('analysis_settings_comparison.json deve essere un oggetto')

    targets = _targets(ttp)
    limits, factors = _limits(protocol)
    counts = _counts(joint)
    rows = [_candidate_scores(candidate, targets, limits, factors)
            for candidate in candidates]

    after = sha256_file(report_path)
    if before != after:
        raise ReportError('archivio sorgente modificato durante la lettura')

    selected_equal = len(comparison) == 0
    provenance_verified = _saved_fields(ttp)
    joint_rows = [row for row in rows if 'joint' in row['selected_by']]
    timing_rows = [row for row in rows if 'timing' in row['selected_by']]
    best_joint = [_brief(row) for row in _rank(joint_rows, 'worst_joint_error')[:5]]
    best_timing = [_brief(row) for row in _rank(timing_rows, 'worst_timing_error')[:5]]

    evidence = {
        'tool': 'training_evidence/summarize_training_evidence.py',
        'report_archive': os.path.basename(report_path),
        'report_archive_sha256': before,
        'report_archive_unchanged': True,
        'scope': ('Ricostruzione descrittiva dei sei errori normalizzati per i soli '
                  'candidati SALVATI. Nessuna simulazione, training, inferenza, '
                  'estrapolazione della distribuzione della shortlist, ne prova sul '
                  'profilo completo del burst.'),
        'target_values': targets,
        'limits': limits,
        'factors': factors,
        'complete_training_counts_from_report': counts,
        'provided_gates': joint.get('gates'),
        'provided_marginal_primary': joint.get('marginal_primary'),
        'run_status': status.get('state') if isinstance(status, dict) else None,
        'provenance': {
            'analysis_settings_comparison': comparison,
            'demo2_and_heldout_settings_equal': selected_equal,
            'training_configuration_provenance_verified': provenance_verified,
            'note': ('Impostazioni Demo2 e heldout uguali quando il confronto e {}. '
                     'training_configuration_provenance_verified viene dal protocollo '
                     'target: un confronto vuoto NON lo rende vero.'),
        },
        'shortlist_calculations_this_script': {
            'note': ('Calcoli di questo script sui soli candidati SALVATI; NON sono la '
                     'distribuzione completa del training e non vanno estrapolati.'),
            'saved_candidate_count': len(rows),
            'best_joint_saved': best_joint,
            'best_timing_saved': best_timing,
        },
        'disclaimers': [
            'Errori normalizzati esplorativi, non z score, probabilita o equivalenza biologica.',
            'Il profilo completo del burst non e testato da questo strumento.',
            'Nessun nuovo beneficio posterior ne impossibilita del modello e dimostrato.',
            'La shortlist salvata non descrive la distribuzione completa del training.',
        ],
    }

    os.makedirs(output_dir)
    _write_evidence(os.path.join(output_dir, 'evidence.json'), evidence)
    _write_csv(os.path.join(output_dir, 'candidate_gaps.csv'), rows, factors)
    _write_summary(os.path.join(output_dir, 'RIEPILOGO.md'), evidence)
    return evidence


def _write_evidence(path, evidence):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(evidence, handle, indent=2, ensure_ascii=False)
        handle.write('\n')


def _write_csv(path, rows, factors):
    header = ['row_id', 'selected_by', 'batch_seed', 'random_seed', 'feature', 'target',
              'value', 'signed_difference', 'normalized_error',
              'pass_strict', 'pass_primary', 'pass_lenient']
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            for feature in FEATURES:
                writer.writerow([
                    row['row_id'], '|'.join(row['selected_by']), row['batch_seed'],
                    row['random_seed'], feature, row['targets'][feature],
                    row['values'][feature], row['signed_difference'][feature],
                    row['errors'][feature],
                    feature in row['passes']['strict'],
                    feature in row['passes']['primary'],
                    feature in row['passes']['lenient'],
                ])


def _fmt(value):
    return 'n/d' if value is None else ('%.6g' % value if isinstance(value, float) else str(value))


def _write_summary(path, evidence):
    provenance = evidence['provenance']
    lines = [
        '# Riepilogo evidenza training',
        '',
        'Strumento locale descrittivo. Nessuna simulazione, training o inferenza. '
        'Rilegge i candidati gia salvati; non modifica il report di origine.',
        '',
        '## Valori target',
        '',
        '| Feature | Target |',
        '|---|---:|',
    ]
    for feature in FEATURES:
        lines.append('| %s | %s |' % (feature, _fmt(evidence['target_values'][feature])))
    lines += [
        '',
        'Limiti: ' + json.dumps(evidence['limits'], ensure_ascii=False) + '. '
        'Fattori: ' + json.dumps(evidence['factors'], ensure_ascii=False) + '.',
        '',
        '## Conteggi completi del training (dal report fornito)',
        '',
        '| Campo | Valore |',
        '|---|---:|',
    ]
    for key, value in evidence['complete_training_counts_from_report'].items():
        lines.append('| %s | %d |' % (key, value))
    gates = evidence.get('provided_gates') or {}
    if gates:
        lines += ['', '| Criterio | Timing | Morfologia | Insieme |', '|---|---:|---:|---:|']
        for name, gate in gates.items():
            lines.append('| %s | %s | %s | %s |' % (
                name, gate.get('timing'), gate.get('morphology'), gate.get('joint')))
    lines += [
        '',
        'Questi conteggi sono completi e provengono dal report fornito. I calcoli della '
        'shortlist qui sotto sono di questo script e NON vanno estrapolati alla '
        'distribuzione completa del training.',
        '',
        '## Provenienza',
        '',
        '- Impostazioni di analisi Demo2 e heldout uguali: %s (confronto %s).'
        % (provenance['demo2_and_heldout_settings_equal'],
           json.dumps(provenance['analysis_settings_comparison'], ensure_ascii=False)),
        '- `training_configuration_provenance_verified` dal protocollo target: %s.'
        % provenance['training_configuration_provenance_verified'],
        '- Un confronto vuoto NON rende vera la provenienza della configurazione di training.',
        '',
        '## Migliori 5 candidati SALVATI (joint, per errore ricalcolato)',
        '',
        '| Row | selected_by | batch | random | worst_joint | worst_timing | fallisce primary | fallisce lenient |',
        '|---:|---|---:|---:|---:|---:|---|---|',
    ]
    for row in evidence['shortlist_calculations_this_script']['best_joint_saved']:
        lines.append('| %s | %s | %s | %s | %s | %s | %s | %s |' % (
            row['row_id'], ','.join(row['selected_by']), _fmt(row['batch_seed']),
            _fmt(row['random_seed']), _fmt(row['worst_joint_error']),
            _fmt(row['worst_timing_error']), ','.join(row['failed_primary']) or '-',
            ','.join(row['failed_lenient']) or '-'))
    lines += [
        '',
        '## Migliori 5 candidati SALVATI (timing, per errore ricalcolato)',
        '',
        '| Row | selected_by | batch | random | worst_timing | worst_joint | fallisce primary | fallisce lenient |',
        '|---:|---|---:|---:|---:|---:|---|---|',
    ]
    for row in evidence['shortlist_calculations_this_script']['best_timing_saved']:
        lines.append('| %s | %s | %s | %s | %s | %s | %s | %s |' % (
            row['row_id'], ','.join(row['selected_by']), _fmt(row['batch_seed']),
            _fmt(row['random_seed']), _fmt(row['worst_timing_error']),
            _fmt(row['worst_joint_error']), ','.join(row['failed_primary']) or '-',
            ','.join(row['failed_lenient']) or '-'))
    lines += [
        '',
        '## Limiti dichiarati',
        '',
    ]
    for item in evidence['disclaimers']:
        lines.append('- ' + item)
    lines += [
        '',
        'Il profilo completo del burst non e testato. Nessun nuovo beneficio posterior '
        'ne impossibilita del modello e dimostrato da questa evidenza.',
        '',
    ]
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Riepilogo locale di evidenza su un archivio report training esistente.')
    parser.add_argument('--report', required=True, help='percorso del report .tar.gz')
    parser.add_argument('--output', required=True, help='nuova directory di output')
    args = parser.parse_args(argv)
    try:
        generate_report(args.report, args.output)
    except ReportError as exc:
        parser.exit(2, 'ERRORE: %s\n' % exc)
    print('Scritti evidence.json, candidate_gaps.csv e RIEPILOGO.md in ' + args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
