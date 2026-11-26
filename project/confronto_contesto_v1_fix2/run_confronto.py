#!/usr/bin/env python3
"""Isolated HPC remeasurement. No simulator/trainer is ever called."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import numpy as np
import json_safe
import run_lock
import task_pool

HERE = Path(__file__).resolve().parent
ARMS=('v42','v43','v43_filtro','contesto_v1')


def read(path,default=None):
    return json.loads(Path(path).read_text(encoding='utf8')) if Path(path).is_file() else default


def write(path, payload):
    json_safe.write_json(Path(path), payload)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    d = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): d.update(block)
    return d.hexdigest()


def checked(path, expected):
    path = Path(path)
    if not path.is_file(): raise ValueError('File assente: '+str(path))
    observed = sha(path)
    if observed != expected: raise ValueError('SHA256 diverso: '+str(path))
    return dict(path=str(path), sha256=observed, bytes=path.stat().st_size)


def code_checks(spec, science=False):
    out = {n: checked(HERE/n, h) for n, h in spec['frozen_sha256'].items()}
    out.update({n:checked(HERE/n,h) for n,h in spec['new_rule_source_sha256'].items()})
    for t in spec['tasks']:
        if t['type'] == 'utsa': out[t['fixture']] = checked(HERE/t['fixture'], t['fixture_sha256'])
    if science:
        opt = spec['inputs']['mk1_options']
        out['mk1_options'] = checked(opt['path'], opt['sha256'])
        for module, expected in spec['author_module_sha256'].items():
            found = importlib.util.find_spec(module)
            if not found or not found.origin: raise ValueError('Modulo ufficiale assente: '+module)
            out[module] = checked(found.origin, expected)
        import mk1_backend
        out['backend'] = mk1_backend.Backend(opt['path']).provenance
    return out


def load_native(item, spec):
    if item['kind'] == 'real':
        target = spec['targets'][item['target']]
        p = HERE/target['spikes_file']
        provenance = checked(p, target['spikes_sha256'])
        with np.load(p, allow_pickle=False) as z: trains = [np.asarray(z[k], float) for k in z.files]
        duration = float(target['duration_s'])
    else:
        provenance = checked(item['raw']['path'], item['raw']['sha256'])
        import observation
        spikes, duration, params, excluded = observation.parse_simulation_raw(item['raw']['path'])
        if excluded: raise ValueError('Raw non completo: '+str(excluded))
        seeds = observation.seeds_from_params(params)
        for k in ('random_seed', 'batch_seed'):
            if seeds.get(k) is None or int(seeds[k]) != int(item[k]):
                raise ValueError('Seme del raw diverso: '+k)
        provenance['seeds'] = seeds
        units = spikes.get('exc_spikes')
        if not isinstance(units, dict) or not units: raise ValueError('Unita native exc assenti')
        trains = list(units.values())
    if not np.isclose(duration, spec['duration_s'], rtol=0, atol=1e-6):
        raise ValueError('Durata inattesa')
    for train in trains:
        if not np.isfinite(train).all() or (train < 0).any() or (train >= duration).any():
            raise ValueError('Spike fuori finestra')
    return trains, duration, provenance


def score_windows(item, detections):
    import filtro_v43 as fv
    out = []
    for w in item.get('windows', []):
        def trusted(t): return not any(a <= t <= b for a, b in w.get('uncertain_regions', []))
        for v, result in detections.items():
            ev = [e for e in result['events'] if w['a'] <= e['peak_s'] < w['b'] and trusted(e['peak_s'])]
            row = dict(task=item['task'], version=v, window=w['id'], group=w['group'],
                       n_detected=len(ev), count_only=w['count_only'], ambiguity=w.get('ambiguity'),
                       uncertain_regions=w.get('uncertain_regions', []))
            if not w['count_only']:
                truth = [t for t in w['truth'] if trusted(t)]
                m = fv.match_one_to_one(truth, ev, .3, interval_mode=True)
                # Consistent legacy exclusion: unmatched detections within .5 s
                # of an annotation-window edge are not counted as false events.
                m['fp_all_unmatched'] = m['fp']
                m['fp'] = sum(w['a']+.5 <= t < w['b']-.5 for t in m['extras'])
                m['precision'] = m['tp']/(m['tp']+m['fp']) if m['tp']+m['fp'] else None
                row.update(m, n_truth=len(truth), scored=True)
            else: row.update(scored=False, note='Conteggio senza tempi: non trattato come zero burst')
            out.append(row)
    return out


def successful_task(run, task, result):
    folder = Path(run)/'tasks'/task
    status = folder/'status.json'
    analysis = folder/'analysis.json'
    return bool(result.get('state') == 'ok' and status.is_file() and analysis.is_file()
                and read(status).get('state') == 'analyzed' and read(analysis).get('reproduction_ok'))


def calibration_success(run,task,result):
    folder=Path(run)/'tasks'/task
    return bool(result.get('state')=='ok' and read(folder/'status.json',{}).get('state')=='calibrated_record'
                and (folder/'context_candidates.json').is_file())


def compare_native_events(detections,references):
    out={}
    for v,expected in references.items():
        observed=detections[v]['events']
        ok=len(observed)==len(expected)
        if ok:
            for x,y in zip(observed,expected):
                if x['scale']!=y['scale'] or any(not np.isclose(x[k],y[k],rtol=0,atol=1e-8)
                                                  for k in ('start_s','end_s','peak_s')):
                    ok=False;break
        out[v+'_native']=dict(ok=bool(ok),problems=[] if ok else ['Native events differ from job147844'])
    return out


def worker(run, task):
    run = Path(run)
    spec = read(run/'protocol_resolved.json')
    item = next(t for t in spec['tasks']+spec.get('calibration_tasks',[]) if t['task'] == task)
    folder = run/'tasks'/task
    folder.mkdir(parents=True, exist_ok=True)
    write(folder/'status.json', dict(state='running', started_utc=utc(), pid=os.getpid()))
    started = time.monotonic()
    try:
        import filtro_v43 as fv
        import detector_v2
        import misure_dopo20 as md
        import detector_contesto as dc
        truth, truth_info, provenance = None, {}, {}
        if item['type']=='calibration':
            import null_contesto
            counts,_,_=null_contesto.generate(item)
            context=dc.inspect(counts,item['duration_s'],spec['context_config'])
            write(folder/'context_candidates.json',{k:v for k,v in context.items() if k!='arrays'})
            write(folder/'status.json',dict(state='calibrated_record',elapsed_s=time.monotonic()-started,finished_utc=utc()))
            return 0
        if item['type'] == 'native':
            trains, duration, provenance = load_native(item, spec)
            counts = detector_v2.bin_counts(trains, duration, .1)
        elif item['type'] == 'utsa':
            checked(HERE/item['fixture'], item['fixture_sha256'])
            with np.load(HERE/item['fixture'], allow_pickle=False) as z: counts = z['fired'].astype(np.int32)
            duration = item['duration_s']
        elif item['type']=='context_null':
            import null_contesto
            counts,truth,truth_info=null_contesto.generate(item)
            duration=item['duration_s']
        else:
            import controlli_sintetici
            counts, truth, truth_info = controlli_sintetici.generate(item)
            duration = item['duration_s']
        detections, candidates, arrays = fv.detect_counts(counts, duration)
        context=dc.inspect(counts,duration,spec['context_config'])
        model=read(run/'calibration_model.json')
        detections['contesto_v1']=dc.apply(context,model)
        arrays.update(context['arrays'])
        write(folder/'context_candidates.json',{k:v for k,v in context.items() if k!='arrays'})
        arrays['fired'] = (counts > 0).astype(np.uint8)
        write(folder/'candidate_scores.json', candidates)
        write(folder/'native_events.json', {v: dict(events=r['events'], summary=r['summary'], veto=r.get('veto'))
                                             for v, r in detections.items()})
        measurements, reproduction, anchor_map, summaries = {}, {}, {}, {}
        if item['type'] == 'native':
            import misura_filtro as mf
            measurements, traces, summaries, anchor_map = mf.measure(
                trains, spec['spike_fs_hz'], duration, spec['inputs']['mk1_options']['path'], detections, spec['targets'])
            arrays['rate_t'], arrays['rate'] = traces['v42']['t'], traces['v42']['rate']
            for v in fv.VERSIONS:
                arrays['anchors_'+v] = traces[v]['burst_times']
            reproduction = {v: mf.compare_reference(measurements[v], item['references'][v], spec['reproduction_tolerance'],v!='v43_filtro')
                            for v in fv.VERSIONS}
            measurements['contesto_v1'],tr,summaries['contesto_v1']=mf.measure_context(
                trains,spec['spike_fs_hz'],duration,spec['inputs']['mk1_options']['path'],
                detections['contesto_v1'],spec['targets'],(arrays['rate_t'],arrays['rate']))
            arrays['anchors_contesto_v1']=tr['burst_times']
            if not np.array_equal(tr['rate'],arrays['rate']) or not np.array_equal(tr['t'],arrays['rate_t']):
                raise ValueError('Context arm changed official rate')
            write(folder/'anchor_map.json', anchor_map)
        else:
            for v, result in detections.items():
                times = [e['peak_s'] for e in result['events']]
                summaries[v] = dict(late=md.late_stats(times), all=md.late_stats(times, 0), time_basis='coarse native occupancy peak; not MK1 anchor')
        reproduction.update(compare_native_events(detections,item.get('native_references',{})))
        truth_metrics = {}
        if truth is not None:
            truth_late = md.late_stats(truth)
            for v, result in detections.items():
                m = fv.match_one_to_one(truth, result['events'], truth_info.get('tolerance_s',.5))
                late = summaries[v]['late']
                for key in ('cv_late', 'ibi_late'):
                    x, y = late[key], truth_late[key]
                    m[key+'_absolute_error'] = abs(x-y) if x is not None and y is not None else None
                truth_metrics[v] = m
        np.savez_compressed(folder/'traces.npz', **arrays)
        ok = all(x['ok'] for x in reproduction.values())
        analysis = dict(task=task, type=item['type'],evaluation_set=item.get('evaluation_set'), duration_s=duration, unit_count=len(counts),
                        reproduction=reproduction, reproduction_ok=ok, measurements=measurements,
                        summaries=summaries, native_counts={v: len(r['events']) for v, r in detections.items()},
                        removed=len(detections['v43_filtro']['veto']['removed']),
                        ignored_new43=len(detections['v43_filtro']['veto']['new_v43_ignored']),
                        native_subset_verified=True, anchor_subset_verified=anchor_map.get('anchor_subset_verified'),
                        truth=truth, truth_info=truth_info, truth_metrics=truth_metrics,
                        context_diagnostics=dict(kappa=model['kappa'],global_context=context['global_context'],
                            proposals=len(context['candidates']),preselected=len(context['preselected']),
                            not_testable=sum(r['reason']=='not_testable' for r in context['candidates']),
                            no_network_excess=sum(r['reason']=='no_positive_network_excess' for r in context['candidates']),
                            note='Rejected or untestable proposals are not proven non-bursts'),
                        annotation_metrics=score_windows(item, detections), provenance=provenance,
                        elapsed_s=time.monotonic()-started)
        write(folder/'analysis.json', analysis)
        state = 'analyzed' if ok else 'reproduction_mismatch'
        write(folder/'status.json', dict(state=state, elapsed_s=time.monotonic()-started, finished_utc=utc()))
        return 0 if ok else 3
    except Exception as exc:
        write(folder/'status.json', dict(state='technical_failure', reason=type(exc).__name__+': '+str(exc),
                                        elapsed_s=time.monotonic()-started, finished_utc=utc()))
        traceback.print_exc()
        return 2


def run_pipeline(run):
    run = Path(run).resolve()
    spec = read(HERE/'PROTOCOLLO.json')
    identity = dict(protocol_sha256=sha(HERE/'PROTOCOLLO.json'), job_id=os.environ.get('SLURM_JOB_ID'))
    try: lock = run_lock.acquire(run, identity)
    except run_lock.LockBusyError:
        print('Run occupata: nessun file modificato', file=sys.stderr)
        return 75
    start, stopped = time.time(), [False]
    signals = {signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGUSR1', signal.SIGTERM)}
    previous_handlers = {sig: signal.getsignal(sig) for sig in signals}
    for sig in signals:
        signal.signal(sig, lambda *_: stopped.__setitem__(0, True))
    rc = 2
    try:
        write(run/'protocol_resolved.json', spec)
        write(run/'plan.json', spec['calibration_tasks']+spec['tasks'])
        write(run/'run_status.json', dict(state='preflight', started_utc=utc(), **identity))
        write(run/'input_checks.json', code_checks(spec, science=True))
        workers = min(spec['resources']['workers'], task_pool.environment_workers(spec['resources']['workers']))
        def command(task, _):
            return [sys.executable, '-B', '-u', HERE/'run_confronto.py', 'worker', '--run', run, '--task', task]
        def on_event(task, result):
            folder = run/'tasks'/task
            folder.mkdir(parents=True, exist_ok=True)
            write(folder/'pool_result.json', result)
            status = folder/'status.json'
            if not status.is_file() or read(status).get('state') == 'running':
                write(status, dict(state=result['state'], reason=result.get('note'), **{'pool_returncode':result.get('returncode')}))
        for stage in ('calibration','native', 'controls'):
            items = spec['calibration_tasks'] if stage=='calibration' else [t for t in spec['tasks'] if (t['type'] == 'native') == (stage == 'native')]
            write(run/'run_status.json', dict(state='running', stage=stage, started_epoch=start, **identity))
            results = task_pool.run_pool([(t['task'], t) for t in items], command, run/'pool_logs',
                                         workers=workers, per_task_timeout=spec['per_task_timeout_s'],
                                         deadline=start+spec['soft_wall_s'], stop=lambda: stopped[0],
                                         on_event=on_event, cwd=HERE)
            write(run/(stage+'_pool.json'), results)
            # Frozen pool contract returns an ordered LIST, not a task dictionary.
            by_task = {result['task']: result for result in results}
            success=calibration_success if stage=='calibration' else successful_task
            bad = [t['task'] for t in items if not success(run, t['task'], by_task.get(t['task'], {}))]
            if bad:
                write(run/'stage_failure.json', dict(stage=stage, tasks=bad))
                raise ValueError('Fase incompleta o riproduzione fallita: '+', '.join(bad[:8]))
            if stage=='calibration':
                import detector_contesto as dc
                model=dc.calibrate([read(run/'tasks'/t['task']/'context_candidates.json') for t in items],
                                   spec['context_config']['target_null_events_per_min'])
                write(run/'calibration_model.json',model)
                ref=spec['calibration_reference']
                if not np.isclose(model['kappa'],ref['kappa'],rtol=1e-10,atol=1e-10) or model['observed_calibration_events']!=ref['observed_calibration_events']:
                    raise ValueError('Calibration did not reproduce frozen development result')
        rc = 0
        write(run/'run_status.json', dict(state='complete', exit_code=0, elapsed_s=time.time()-start, finished_utc=utc(), **identity))
    except Exception as exc:
        write(run/'run_status.json', dict(state='partial' if stopped[0] else 'failed', exit_code=2,
                                          reason=type(exc).__name__+': '+str(exc), elapsed_s=time.time()-start,
                                          finished_utc=utc(), **identity))
        traceback.print_exc()
    finally:
        try:
            import report_filtro
            report_filtro.generate(run, spec)
        except Exception as exc:
            rc = 2
            write(run/'plot_or_report_error.json', dict(reason=type(exc).__name__+': '+str(exc)))
            s = read(run/'run_status.json');s.update(state='report_failed', exit_code=2);write(run/'run_status.json', s)
        finally:
            run_lock.release(run, lock['token'])
            import report_filtro
            try: report_filtro.archive(run, spec)
            finally:
                for sig, handler in previous_handlers.items(): signal.signal(sig, handler)
    return rc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('run', 'worker', 'finalize','preflight-failed'))
    p.add_argument('--run', required=True)
    p.add_argument('--task')
    p.add_argument('--phase',choices=('integrity','tests'))
    p.add_argument('--exit-code',type=int,default=2)
    args = p.parse_args()
    if args.action=='preflight-failed':
        code=args.exit_code if args.exit_code!=0 else 2
        reason=('Controllo integrita fallito' if args.phase=='integrity' else 'Test preliminari falliti')
        reason+=': analisi non avviata; leggere slurm_JOBID.err e slurm_JOBID.out.'
        write(Path(args.run)/'run_status.json',dict(state='preflight_failed',phase=args.phase,
            exit_code=code,reason=reason,finished_utc=utc()))
        print(reason,file=sys.stderr)
        return code
    if args.action == 'worker': return worker(args.run, args.task)
    if args.action == 'run': return run_pipeline(args.run)
    run = Path(args.run);spec = read(HERE/'PROTOCOLLO.json')
    if run_lock.inspect(run)['state'] not in ('missing', 'stale_same_host'):
        print('Finalizzazione rifiutata: run occupata', file=sys.stderr);return 75
    if not (run/'run_status.json').is_file(): write(run/'run_status.json', dict(state='failed_before_pipeline', exit_code=2))
    import report_filtro
    try: report_filtro.generate(run, spec)
    finally: report_filtro.archive(run, spec)
    return 2


if __name__ == '__main__': raise SystemExit(main())
