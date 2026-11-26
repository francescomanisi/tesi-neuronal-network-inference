"""Report leggero, anche dopo un job parziale; solo libreria standard."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import tarfile
import sys


def read(path,default=None):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {} if default is None else default


def collect(run):
    run=Path(run).resolve()
    rows=[read(f) for f in sorted((run/'cases').glob('*/status.json'))]
    state=read(run/'run_status.json');job=read(run/'job_exit.json')
    target=read(run/'target/reference/quality.json')
    complete=[r for r in rows if r.get('state') not in ('censored_early_stop','source_incomplete_or_error','analysis_error')]
    grouped=defaultdict(list)
    for row in rows:
        if row.get('phase')=='validation':grouped[row.get('source_candidate_id')].append(row)
    def fmt(x):return 'n/d' if x is None else f'{x:.4g}'
    lines=['# Rianalisi del pilota dal prior — QC esplorativo','',
        f"Stato: {state.get('state')}; exit script {state.get('exit_code')}; exit job {job.get('exit_code')}.",
        f"Casi con stato disponibile: {len(rows)}/221. Nuove simulazioni: 0.",
        f"Stati: {dict(Counter(r.get('state') for r in rows))}",
        '', 'Rilevatore e preprocessing originali invariati. QC della baseline e normalizzazione prima delle misure di forma. Non recupera eventi che il detector non aveva individuato.',
        'Criterio principale: ampiezza sopra baseline >=5% del picco e >=5 volte MAD*1.4826 delle fluttuazioni pre-picco; criteri esplorativi, non convalida biologica. MAD del rate non e rumore strumentale.',
        'Eventi scartati e ampiezze originali conservati. Nessun denominatore corretto artificialmente, nessun clipping del profilo normalizzato.',
        'Una baseline inadeguata puo dipendere anche da un burst molto lungo: QC negativo non significa assenza di burst o attivita non biologica.',
        'Gli arresti a 10.1 s sono censurati, non simulazioni complete senza burst. Le classificazioni di plateau/ritorno sono descrittive e possono sovrapporsi.',
        '',f"Riferimento: {target.get('qc_accepted_epochs')} epoche QC su {target.get('peaks_common_window')} picchi.",
        '', '## Sensibilita dei conteggi', '', '| Escursione minima / picco | Moltiplicatore fluttuazioni | Run completi confrontabili |','|---|---|---|']
    for relative in (.02,.05,.1):
        for snr in (2,5,10):
            count=sum(any(s['relative']==relative and s['snr']==snr and s['comparable'] for s in r.get('sensitivity',[])) for r in complete)
            lines.append(f'| {relative} | {snr} | {count}/{len(complete)} |')
    lines+=['','## Ripetizioni gia disponibili','',
        'Nuova analisi sugli stessi semi gia esaminati: NON una nuova validazione indipendente. Mediane solo sui casi QC confrontabili; leggere il denominatore.',
        '', '| Circuito | Casi QC / disponibili | RMSE forma | Occupazione >80% nel primo secondo | Frazione area tardiva 1-3 s |','|---|---|---|---|---|']
    for cid,items in sorted(grouped.items()):
        good=[r for r in items if r.get('state')=='qc_comparable']
        vals=[]
        for key in ('normalized_profile_rmse','occupancy80_first_second_median','late_area_fraction_median'):
            x=[r[key] for r in good if r.get(key) is not None]
            vals.append(fmt(median(x)) if x else 'n/d')
        lines.append(f"| {cid} | {len(good)}/{len(items)} | "+' | '.join(vals)+' |')
    lines+=['', 'Riferimento: occupazione80='+fmt(target.get('occupancy80_first_second_median'))+'; frazione area tardiva='+fmt(target.get('late_area_fraction_median'))+'.',
        '', 'Area tardiva: integrale positivo normalizzato da 1 a 3 s diviso per quello da 0 a 3 s. Occupazione80: frazione del primo secondo sopra 80% del picco sopra baseline. Non sono probabilita.',
        'Durate al 10/50% usano i primi attraversamenti attorno al picco; oscillazioni successive sono descritte da area/coda, non dalla sola larghezza. Attraversamenti mancanti riportati come null.',
        'Altezza per elettrodo nel riferimento e per neurone nel modello: interpretazione esplorativa. Quartili tra eventi, non intervalli di confidenza.',
        f"Input controllati: {state.get('protected_inputs')}; modificati: {state.get('changed_inputs')}.",
        'Nessun nuovo posterior, nessuna nuova graduatoria convalidata, nessuna ricerca adattiva eseguita. Prima di una nuova ricerca occorre interpretare casi esclusi e stabilita delle misure.', '']
    if state.get('error'):lines+=['```text',state['error'],'```']
    (run/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    (run/'REPORT.json').write_text(json.dumps({'run_status':state,'job_exit':job,'target':target,'cases':rows},indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    keys=list(dict.fromkeys(k for r in rows for k,v in r.items() if not isinstance(v,(dict,list))))
    with (run/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    files=[]
    for f in run.rglob('*'):
        if not f.is_file() or f.is_symlink() or '__pycache__' in f.parts:continue
        if f.name=='rate.npz' or f.suffix in ('.pickle','.pyc','.gz'):continue
        if f.suffix in ('.json','.md','.csv','.npz','.png','.pdf','.py','.sh','.slurm','.txt') or f.name=='SHA256SUMS':files.append(f)
    logs=[]
    for f in list(run.glob('*.out'))+list(run.glob('*.err')):
        with f.open('rb') as h:
            h.seek(max(0,f.stat().st_size-12000));logs.append(f.name+'\n'+h.read().decode('utf-8',errors='replace'))
    (run/'log_tails.txt').write_text('\n'.join(logs),encoding='utf-8');files.append(run/'log_tails.txt')
    archive=run/'report_rianalisi_da_condividere.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for f in sorted(set(files)):tar.add(f,arcname='report_rianalisi/'+f.relative_to(run).as_posix(),recursive=False)
    print('REPORT:',archive)


if __name__=='__main__':collect(sys.argv[1])
