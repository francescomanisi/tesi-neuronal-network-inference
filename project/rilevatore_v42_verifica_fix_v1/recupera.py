"""Recover the v4.2 report from saved JSON, without rerunning analyses."""
import argparse
import json
import shutil
import traceback
from pathlib import Path

from core import write, digest
from run import aggregate_s, report

REQUIRED = ('S_results.json', 'S_selection.json', 'S_failures.json', 'R_recordings.json', 'R_windows.json')


def load_checked(source):
    data = {name: json.loads((source / name).read_text(encoding='utf-8')) for name in REQUIRED}
    selection, records = data['S_selection.json'], data['S_results.json']
    if not isinstance(records, list) or not records:
        raise ValueError('S_results.json vuoto o non valido')
    items = selection['items']
    selected = {str(item[0]): str(item[1]) for item in items}
    if len(selected) != len(items) or len(items) != selection['n_145197'] + selection['n_145246']:
        raise ValueError('Selezione con duplicati o numerosita incoerente')
    failures = data['S_failures.json']
    failed_tasks = {r['task'] for r in failures}
    if not failed_tasks.issubset(selected):
        raise ValueError('Task fallito non presente nella selezione')
    seen = set()
    for r in records:
        key = (r['task'], r['view'])
        if key in seen or r['task'] not in selected or r['view'] not in ('native', 'mea60'):
            raise ValueError('Risultati duplicati o fuori selezione: '+str(key))
        if str(r['source']) != selected[r['task']]:
            raise ValueError('Sorgente del task incoerente: '+r['task'])
        seen.add(key)
        if r['state'] != 'analyzed' and not r['state'].startswith('excluded_'):
            raise ValueError('Stato non supportato: '+r['state'])
        if r['state'] == 'analyzed':
            for name in ('official', 'v41', 'v42'):
                frame = r[name]
                if not isinstance(frame['n_peaks'], int) or frame['n_peaks'] < 0 or len(frame['peaks_s']) != frame['n_peaks']:
                    raise ValueError('Picchi incoerenti: '+str(key))
            for name in ('v41', 'v42'):
                for field in ('state', 'n_events', 'long_added', 'features', 'summary'):
                    if field not in r[name]:
                        raise ValueError('Campo mancante: '+name+'.'+field)
    expected = {(task, view) for task in selected if task not in failed_tasks for view in ('native', 'mea60')}
    if seen != expected:
        raise ValueError('Risultati incompleti o task falliti con risultati: attesi %d, trovati %d' % (len(expected), len(seen)))
    R = data['R_recordings.json'], data['R_windows.json']
    if len(R[0]) != 6 or len(R[1]) != 18 or len({r['window'] for r in R[1]}) != 18:
        raise ValueError('Parte R incompleta: attese 6 registrazioni e 18 finestre uniche')
    return records, failures, R, selection


def transitions(records):
    out = []
    for origin in sorted({r['origin'] for r in records}):
        for view in ('native', 'mea60'):
            rows = [r for r in records if r['origin'] == origin and r['view'] == view and r['state'] == 'analyzed']
            old_bad = [r for r in rows if r['v41']['state'] != 'measured']
            old_zero = [r for r in rows if r['v41']['n_events'] == 0]
            out.append(dict(origin=origin, view=view, analyzed=len(rows),
                v41_measured=sum(r['v41']['state']=='measured' for r in rows),
                v42_measured=sum(r['v42']['state']=='measured' for r in rows),
                newly_measured=sum(r['v42']['state']=='measured' for r in old_bad),
                lost_measured=sum(r['v41']['state']=='measured' and r['v42']['state']!='measured' for r in rows),
                previously_unmeasurable=len(old_bad), previous_zero_events=len(old_zero),
                recovered_from_zero=sum(r['v42']['state']=='measured' for r in old_zero),
                tasks_with_long_added=sum(r['v42']['long_added']>0 for r in rows)))
    return out


def recover(source, out):
    source, out = Path(source).resolve(), Path(out).resolve()
    if source == out or source in out.parents or out in source.parents:
        raise ValueError('Output e sorgente devono essere disgiunti; nessuna sovrascrittura del vecchio run')
    for name in (*REQUIRED, 'S_summary.json', 'REPORT.md', 'run_status.json'):
        if (out/name).exists():
            raise FileExistsError('Output gia presente: '+str(out/name))
    out.mkdir(parents=True, exist_ok=True)
    write(out/'run_status.json',dict(state='recovering',source=str(source)))
    records, failures, R, selection = load_checked(source)
    for name in REQUIRED:
        shutil.copyfile(source/name, out/name)
    for name in ('S_error.txt', 'run_status.json', 'job_exit.json'):
        if (source/name).is_file():
            shutil.copyfile(source/name, out/('ORIGINAL_'+name))
    S = aggregate_s(records, out)
    changes = transitions(records)
    write(out/'S_transitions.json', changes)
    analyzed = [r for r in records if r['state']=='analyzed']
    missing = sum('self_control_max_abs_diff' not in r for r in analyzed)
    provenance = dict(source=str(source), mode='recover_saved_json_no_rerun',
        source_hashes={name:digest(source/name) for name in REQUIRED},
        tasks=len(selection['items']), records=len(records), analyzed_records=len(analyzed),
        excluded_records=len(records)-len(analyzed), worker_failures=len(failures),
        missing_internal_controls=missing,
        claim='Report ricostruito, non nuova analisi o validazione scientifica; controlli mancanti espliciti')
    write(out/'RECOVERY_PROVENANCE.json', provenance)
    notes = ['Report recuperato dai JSON gia salvati: nessuna simulazione o rilevazione ripetuta.',
             'Il run originale si e interrotto nel riepilogo per KeyError: self_control_max_abs_diff.',
             'I controlli interni assenti restano NON REGISTRATI. Non sono stati inventati o considerati superati.']
    report(out, S, R, notes)
    with (out/'REPORT.md').open('a',encoding='utf-8') as f:
        f.write('\n## Transizioni di misurabilita per gruppo\n\n')
        f.write('| Gruppo | Vista | Analizzate | v4.1 misurabili | v4.2 misurabili | Recuperate | Perse | Da zero recuperate |\n|---|---|---:|---:|---:|---:|---:|---:|\n')
        for e in changes:
            f.write('| {origin} | {view} | {analyzed} | {v41_measured} | {v42_measured} | {newly_measured} | {lost_measured} | {recovered_from_zero}/{previous_zero_events} |\n'.format(**e))
        for e in changes:
            if e['origin']=='job145246' and e['view']=='mea60':
                f.write('\nNel gruppo job145246/MEA60: %d non misurabili in v4.1, di cui %d con zero eventi e %d con eventi insufficienti.\n' %
                        (e['previously_unmeasurable'],e['previous_zero_events'],e['previously_unmeasurable']-e['previous_zero_events']))
        f.write('Le percentuali sono descrittive delle stesse simulazioni di sviluppo, non accuratezza rispetto ad annotazioni indipendenti.\n')
        f.write('Il recupero non produce nuove figure: il job originale non ha aggiunto eventi lunghi nelle 6 registrazioni reali, quindi R_figure era vuota.\n')
    internal_failed = sum(e['self_control_failed'] for e in S)
    complete = not failures and not internal_failed
    write(out/'run_status.json',dict(state='recovery_complete' if complete else 'recovery_partial',
        scientific_validation='not_established', internal_controls='not_recorded' if missing else 'see_S_summary',
        tasks=len(selection['items']), records=len(records), worker_failures=len(failures)))
    return 0 if complete else 3


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    args=p.parse_args()
    try:
        code=recover(args.source,args.out)
        print('Riepilogo recuperato:',Path(args.out)/'REPORT.md')
        return code
    except Exception:
        print(traceback.format_exc(), end='')
        return 2


if __name__=='__main__':
    raise SystemExit(main())
