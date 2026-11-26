"""Diagnostica dei burst; non seleziona soglie e non esegue inferenza."""
import argparse
import csv
import hashlib
import inspect
import json
import pickle
import sys
import tarfile
import traceback
from copy import deepcopy
from pathlib import Path

import numpy as np
import json_safe
import quality_core
from spiq_io import read_meta, read_spikes, to_samples

ROOT = Path(__file__).resolve().parent
ARCHIVE = 'report_validazione_burst_utsa_da_condividere.tar.gz'
FEATURES = ['burst_interval_mean', 'burst_interval_cv', 'burst_width_mean',
            'burst_offset_time_mean']
PROTOCOL = dict(local_window_s=200.1, zoom_s=20, ratios=['official', .5, .2],
                seed=20241121, minimum_bursts_for_features=3,
                remainder='included and explicitly marked shorter',
                local_rate='slice of globally preprocessed rate; no new smoothing at boundaries',
                manual_labels='blank; no ground truth or accuracy claims',
                morphology='strict original QC, no clipping or threshold relaxation',
                new_simulation=False, new_training=False)


def write_json(path, value):
    Path(path).write_text(json_safe.dumps(value), encoding='utf-8', newline='\n')


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def windows(duration, length=200.1):
    for i in range(int(np.ceil(duration / length))):
        start = i * length
        end = min(duration, (i + 1) * length)
        if end - start > 1e-8:
            yield i, start, end


def four_features(stats):
    peaks = np.asarray(stats['burst_times'], float)
    if len(peaks) < 3:
        return dict.fromkeys(FEATURES), 'fewer_than_3_bursts'
    ibi = np.diff(peaks)
    ips = np.asarray(stats['burst_width_ips'], float)
    widths = np.asarray(stats['burst_widths'], float)
    if (ips.shape != (len(peaks), 2) or widths.shape != peaks.shape or
            not np.isfinite(ibi).all() or not (ibi > 0).all()):
        raise ValueError('inconsistent peak/width arrays')
    values = [ibi.mean(), ibi.std() / ibi.mean(), widths.mean(),
              (ips[:, 1] - peaks).mean()]
    if not np.isfinite(values).all():
        raise ValueError('nonfinite temporal features')
    return dict(zip(FEATURES, map(float, values))), 'exploratory_not_validated'


class Backend:
    def __init__(self, models):
        from brian2 import second
        from automind.sim import b2_interface, runners  # required import order
        from automind.utils import data_utils
        from automind.analysis import spikes_summary
        self.du, self.ss, self.second = data_utils, spikes_summary, second
        path = Path(models) / '5065886_MK1_params_dict_analysis_updated.pickle'
        # Trusted existing author artifact on HPC, never an uploaded pickle.
        with path.open('rb') as f:
            self.params = pickle.load(f)
        self.settings = self.params['params_analysis']
        self.ratio = float(self.settings['min_burst_height_ratio'])
        self.fs = float(second / self.settings['dt_poprate'])
        self.provenance = {'params_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                           'settings_repr': {k: repr(v) for k, v in self.settings.items()},
                           'rate_bin_dt_repr': repr(self.params['params_settings']['dt'])}

    def rate(self, trains, fs, duration):
        self.du.set_all_seeds(PROTOCOL['seed'])
        spikes = self.du.convert_spike_array_to_dict(to_samples(trains, fs), fs, 'exc_spikes')
        p = self.settings
        rates = self.ss.compute_poprate_from_spikes(
            spikes, t_collect=(0, duration), dt=p['dt_poprate'] / self.second,
            dt_bin=self.params['params_settings']['dt'] / self.second,
            pop_sampler=p['pop_sampler'], smooth_std=p['smooth_std'])
        rate = self.ss.compute_average_pop_rates(rates, p['pop_sampler'])
        return np.asarray(rates['t_ds'], float), np.asarray(rate, float)

    def detect(self, rate, ratio):
        self.du.set_all_seeds(PROTOCOL['seed'])
        p = {k: deepcopy(v) for k, v in self.settings.items() if 'burst_' in k}
        p['min_burst_height_ratio'] = ratio
        p['verbose'] = False
        # Original detector; avoid unnecessary O(N^2) pairwise kernel correlation.
        return self.ss.get_popburst_peaks(rate, fs=self.fs, **p)

    def provenance_files(self, out):
        import importlib.metadata
        self.provenance['versions'] = {p: importlib.metadata.version(p) for p in ['numpy','scipy','brian2']}
        for name in ['get_popburst_peaks', 'compute_poprate_from_spikes', 'compute_average_pop_rates']:
            source = inspect.getsource(getattr(self.ss, name))
            (out / (name + '.txt')).write_text(source, encoding='utf-8', newline='\n')
        write_json(out / 'analysis_settings.json', self.provenance)
        # Real AutoMIND synthetic preflight: compare our four-feature adapter
        # against the author's summary implementation, independent of UTSA.
        grid = np.arange(0, 30, 1/self.fs)
        rate = sum(100*np.exp(-((grid-p)/.1)**2) for p in [5,12,23])
        self.du.set_all_seeds(PROTOCOL['seed'])
        stats = self.ss.get_popburst_peaks(rate, fs=self.fs, min_burst_height=1,
                    min_burst_height_ratio=.5, min_burst_distance=1,
                    burst_win=[-.5,.5], use_burst_prominence=True,
                    burst_wlen=2, burst_rel_height=.95, verbose=False)
        if len(stats['burst_times']) != 3:
            raise ValueError('real detector preflight failed: expected 3 synthetic bursts')
        actual, _ = four_features(stats)
        reference = self.ss.compute_burst_summaries(stats).iloc[0]
        if not np.allclose([actual[k] for k in FEATURES], [reference[k] for k in FEATURES], rtol=1e-10, atol=1e-10):
            raise ValueError('four-feature adapter differs from AutoMIND summaries')
        write_json(out/'real_backend_preflight.json',dict(state='passed', synthetic=True,
                    detected=3, feature_comparison='matches original AutoMIND formulas'))


def rate_diagnostics(t, rate):
    finite = rate[np.isfinite(rate)]
    dt = np.diff(t)
    return dict(samples=len(rate), t_shape=list(t.shape), rate_shape=list(rate.shape),
                t_start=float(t[0]) if len(t) else None, t_end=float(t[-1]) if len(t) else None,
                dt_min=float(dt.min()) if len(dt) else None,
                dt_max=float(dt.max()) if len(dt) else None,
                minimum=float(finite.min()) if len(finite) else None,
                maximum=float(finite.max()) if len(finite) else None,
                negative_count=int((rate < 0).sum()), nonfinite_count=int((~np.isfinite(rate)).sum()))


def morphology(t, rate, stats, label, out):
    record = rate_diagnostics(t, rate)
    try:
        summary, rows, profiles, _, _ = quality_core.analyze(
            {'t_ds': t, 'avgpop_rate': rate}, stats, label)
        record.update(state=summary['state'], summary=summary)
        if profiles:
            np.savez_compressed(out / 'profile.npz', grid=quality_core.old.GRID, **profiles)
    except Exception as exc:
        record.update(state='technical_error', error=type(exc).__name__ + ': ' + str(exc),
                      traceback=traceback.format_exc())
    write_json(out / 'morphology.json', record)
    return record


def event_rows(stats, start, end, recording, method, window_id):
    peaks = np.asarray(stats['burst_times'], float)
    heights = np.asarray(stats['burst_heights'], float)
    if peaks.ndim != 1 or peaks.shape != heights.shape or not np.isfinite(peaks).all():
        raise ValueError('invalid event arrays')
    if (np.diff(peaks) <= 0).any() or (peaks < 0).any() or (peaks >= end-start).any():
        raise ValueError('event outside its window or unordered')
    return [dict(recording=recording, method=method, window_id=window_id,
                 peak_s=float(p+start), height=float(h),
                 boundary_distance_s=float(min(p, end-start-p))) for p, h in zip(peaks, heights)]


def review_windows(duration, events):
    width = min(20., duration)
    selected = [(0., 'beginning'), ((duration-width)/2, 'middle'), (duration-width, 'end')]
    global_peaks = np.array([r['peak_s'] for r in events if r['method'] == 'global_official'])
    alternatives = sorted(set(r['peak_s'] for r in events if r['method'] != 'global_official'))
    # Deterministic enriched sample, not an unbiased error-rate sample.
    disagreements = [p for p in alternatives if not len(global_peaks) or np.min(abs(global_peaks-p)) > .05]
    for p in disagreements:
        a = min(max(0, p-width/2), duration-width)
        if all(abs(a-b) >= width for b, _ in selected):
            selected.append((a, 'disagreement_enriched'))
        if len(selected) >= 6:
            break
    return [(i, a, a+width, kind) for i, (a, kind) in enumerate(selected)]


def analyze(folder, backend, output):
    from plots import overview, zoom
    meta = read_meta(folder)
    trains, check = read_spikes(folder, meta)
    if meta['duration_consistent'] is False or check['problems']:
        raise ValueError('input QC requires review: ' + repr((meta, check)))
    name = folder.name[:-4]
    identifier = name + '_' + hashlib.sha256(str(folder.resolve()).encode()).hexdigest()[:8]
    out = output / 'recordings' / identifier
    out.mkdir(parents=True)
    write_json(out / 'input.json', dict(folder=str(folder), metadata=meta, spike_check=check,
                source_hashes={str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [folder/'meta.toml'] + sorted((folder/'SPK').glob('spk_*.txt'))}))
    t, rate = backend.rate(trains, meta['fs'], meta['duration_s'])
    if (t.ndim != 1 or rate.shape != t.shape or len(t) < 2 or
            not np.isfinite(t).all() or not np.isfinite(rate).all() or not (np.diff(t)>0).all()):
        raise ValueError('invalid rate/time arrays')
    if not np.allclose(np.diff(t), 1/backend.fs, rtol=0, atol=1e-8):
        raise ValueError('rate dt disagrees with detector sampling frequency')
    np.savez_compressed(out / 'rate_trace.npz', t=t, rate=rate)
    events, counts, errors, annotations = [], [], [], []
    methods = [('official', backend.ratio), ('r05', .5), ('r02', .2)]
    spans = [('global', -1, 0., meta['duration_s'])] + [
        ('local', i, a, b) for i, a, b in windows(meta['duration_s'])]
    for scope, index, a, b in spans:
        mask = (t >= a-1e-9) & (t < b-1e-9)
        y, ts = rate[mask], t[mask]-a
        for method, ratio in methods:
            key = scope + '_' + method
            row = dict(recording=name, method=key, window_id=index, start_s=a, end_s=b,
                       ratio=ratio, shorter_window=(scope=='local' and b-a < 200.1-1e-8))
            try:
                stats = backend.detect(y, ratio)
                # Detector indexes from 0; offset for any nonzero first rate-bin center.
                origin = float(ts[0])
                stats['burst_times'] = np.asarray(stats['burst_times']) + origin
                stats['burst_width_ips'] = np.asarray(stats['burst_width_ips']) + origin
                values, state = four_features(stats)
                row.update(values, state=state, n_bursts=len(stats['burst_times']))
                events.extend(event_rows(stats, a, b, name, key, index))
                if scope == 'local' and method == 'official' and not row['shorter_window']:
                    diagdir = out / ('window_%02d' % index)
                    diagdir.mkdir()
                    qc = morphology(ts, y, stats, name, diagdir)
                    row['morphology_state'] = qc['state']
                    if qc['state'] == 'technical_error':
                        errors.append(dict(method=key, window=index, error=qc['error']))
            except Exception as exc:
                row.update(state='technical_error', error=str(exc))
                errors.append(dict(method=key, window=index, traceback=traceback.format_exc()))
            counts.append(row)
    write_csv(out/'counts_features.csv', counts)
    write_csv(out/'events.csv', events, ['recording','method','window_id','peak_s','height','boundary_distance_s'])
    write_json(out/'errors.json', errors)
    overview(out/'overview.svg', t, rate, events, name)
    for i, a, b, kind in review_windows(meta['duration_s'], events):
        zoom(out/('zoom_%02d.svg' % i), t, rate, trains, events, a, b, name, kind)
        annotations.append(dict(recording=name, window_id=i, start_s=a, end_s=b,
                                selection=kind, reviewed='', notes=''))
    write_csv(out/'windows_to_review.csv', annotations)
    write_csv(out/'manual_events.csv', [], ['recording','window_id','start_s','end_s','peak_s',
                'label_burst_not_burst_uncertain','reviewer','notes'])
    rows = ['<html><meta charset="utf-8"><title>UTSA review</title><body>',
            '<p>Annotare prima su trace/raster, poi confrontare i marcatori. Nessuna soglia selezionata.</p>']
    rows += ['<p><a href="%s">%s</a></p>' % (p.name, p.name) for p in sorted(out.glob('*.svg'))]
    (out/'index.html').write_text('\n'.join(rows)+'</body></html>\n',encoding='utf-8')
    return dict(recording=name, directory=identifier, spikes=check['n_spikes'],
                duration_s=meta['duration_s'], technical_errors=len(errors),
                counts={r['method']: r.get('n_bursts') for r in counts if r['window_id']==-1})


def archive(run):
    dest = run/ARCHIVE
    with tarfile.open(dest, 'w:gz') as tar:
        for p in sorted(run.rglob('*')):
            if p.is_file() and p != dest and '__pycache__' not in p.parts and 'matplotlib_cache' not in p.parts:
                tar.add(p, arcname=str(Path(run.name)/p.relative_to(run)))
    return dest


def run(args, backend=None):
    output = Path(args.run).resolve()
    data = Path(args.data_root).resolve()
    if output == data or data in output.parents or output in data.parents:
        raise ValueError('output and input must be disjoint')
    output.mkdir(parents=True, exist_ok=True)
    if (output/'run_status.json').exists():
        raise ValueError('existing run: use a new output directory')
    results, failures = [], []
    write_json(output/'protocol.json', PROTOCOL)
    write_json(output/'run_status.json', {'state':'running'})
    try:
        backend = backend or Backend(args.modelli)
        backend.provenance_files(output)
        folders = sorted(p for p in data.rglob('*.dat') if p.is_dir())
        if not folders:
            raise ValueError('no .dat directories')
        for folder in folders:
            print('Analisi:', folder.name, flush=True)
            try:
                results.append(analyze(folder, backend, output))
            except Exception:
                failures.append(dict(folder=str(folder), traceback=traceback.format_exc()))
        rc = 3 if failures or any(r['technical_errors'] for r in results) else 0
    except Exception:
        failures.append(dict(traceback=traceback.format_exc()))
        rc = 2
    write_json(output/'results.json', results)
    write_json(output/'failures.json', failures)
    write_json(output/'run_status.json', dict(state='finished' if rc==0 else 'partial_or_failed',
               exit_code=rc, recordings_completed=len(results), recordings_failed=len(failures)))
    lines = ['# Validazione esplorativa del rilevatore UTSA', '',
             'Nessuna inferenza e nessuna soglia convalidata automaticamente.',
             'Aprire recordings/*/index.html; compilare manual_events.csv e windows_to_review.csv.',
             'Le finestre di disaccordo sono un campione arricchito: non stimano precisione/recall.',
             'Le finestre iniziale/centrale/finale sono prefissate; cercare anche eventi mancati da tutti i metodi.',
             'Due burst non bastano per stimare la variabilita: feature lasciate vuote.',
             'Globale e locale usano lo stesso rate: cambiano contesto e massimo della finestra.',
             'Non concatenare intervalli attraverso finestre e non usare queste feature nel posterior senza verifica.',
             'I canali del raster sono ordinati come i file SPK, non sono necessariamente singoli neuroni.',
             'Morphology technical_error e diverso da qc_insufficient_epochs: leggere morphology.json.', '',
             'Exit code: %s; registrazioni complete: %d; fallite: %d.' % (rc,len(results),len(failures))]
    for r in results:
        lines.append('- %s: %s; errori tecnici %d' % (r['recording'],r['counts'],r['technical_errors']))
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    archive(output)
    return rc


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-root',required=True)
    p.add_argument('--modelli',required=True)
    p.add_argument('--run',required=True)
    sys.exit(run(p.parse_args()))
