"""Regression audit: frozen v4 vs candidate v4.1, all sources read only."""
import argparse
import csv
import json
import pickle
import traceback
from pathlib import Path
import numpy as np
from core import write,digest
from check_cached import analyze
import detector_v41
import detector_v4
import detector_v2
import matching


def plot(path,counts,t,signal,old,new,a,b,title,ylabel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    m=(t>=a)&(t<b);axes[0].plot(t[m],signal[m],lw=.7,color='black')
    for label,color,events in [('v4','blue',old),('v4.1','crimson',new)]:
        axes[0].plot([],[],color=color,label=label)
        for e in events:
            if a<=e['peak_s']<b:axes[0].axvline(e['peak_s'],color=color,lw=.8,alpha=.6)
    axes[0].set_ylabel(ylabel);axes[0].set_title(title);axes[0].legend()
    lo=int(a/.1);hi=min(counts.shape[1],int(np.ceil(b/.1)))
    axes[1].imshow(counts[:,lo:hi]>0,aspect='auto',origin='lower',interpolation='nearest',
                   extent=(a,b,-.5,len(counts)-.5),cmap='Greys',vmin=0,vmax=1)
    axes[1].set_ylabel('Occupazione canali / bin 100 ms');axes[1].set_xlabel('Tempo (s)')
    axes[1].set_xlim(a,b);fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(str(path)+'.'+ext,dpi=150)
    plt.close(fig)


def real_case(spikes_path,options_path,duration,out,label):
    from reference import prepare
    from run import official,source_rates
    with Path(spikes_path).open('rb') as f:data=pickle.load(f)
    data,trains,info=prepare(data,duration)
    with Path(options_path).open('rb') as f:opts=pickle.load(f)
    t,rate,burst,_=source_rates(data,opts,official())
    counts=detector_v2.bin_counts(trains,data['t_end'],.1)
    old=detector_v4.detect_counts(counts,data['t_end'])
    new=detector_v41.detect_counts(counts,data['t_end'])
    out.mkdir(parents=True,exist_ok=True)
    write(out/'v4_events.json',old['events']);write(out/'v41_events.json',new['events'])
    write(out/'v41_summary.json',new['summary'])
    write(out/'source.json',dict(**info,path=str(spikes_path),sha256=digest(spikes_path),
                                options_sha256=digest(options_path),official_peaks=burst['burst_times']))
    plot(out/'traccia_completa',counts,t,rate,old['events'],new['events'],0,data['t_end'],label,'Rate (Hz)')
    for i,a in enumerate(np.arange(0,data['t_end'],25.)):
        plot(out/f'D{i+1:02d}',counts,t,rate,old['events'],new['events'],a,min(a+25,data['t_end']),label,'Rate (Hz)')
    return dict(case=label,old=len(old['events']),new=len(new['events']),official=len(burst['burst_times']),
                check_false_rate_per_min=new['summary']['check_false_rate_per_min'])


def simulation_case(folder,out,options):
    from run import parse_raw,official,source_rates
    rawrecord=json.loads((folder/'native.json').read_text());raw=Path(rawrecord['source'])
    if digest(raw)!=rawrecord['raw_sha256']:raise ValueError('Changed simulator raw')
    if digest(options)!=rawrecord['options_sha256']:raise ValueError('Changed simulator analysis options')
    data=parse_raw(raw)
    with Path(options).open('rb') as f:opts=pickle.load(f)
    t,rate,burst,_=source_rates(data,opts,official())
    trains=[a for pop,units in data.items() if pop!='t_end' and pop.split('_')[0] in opts['params_analysis']['pop_sampler']
            for a in units.values()]
    counts=detector_v2.bin_counts(trains,data['t_end'],.1)
    old=rawrecord['v4_events'];new=detector_v41.detect_counts(counts,data['t_end'])
    out.mkdir(parents=True,exist_ok=True)
    write(out/'v41_events.json',new['events']);write(out/'v41_summary.json',new['summary'])
    write(out/'source.json',dict(path=str(raw),sha256=digest(raw),selection='known regression case, not independent',
                               official_peaks=burst['burst_times']))
    plot(out/'traccia_completa',counts,t,rate,old,new['events'],0,data['t_end'],raw.parent.name,'Rate (Hz)')
    return dict(case=raw.parent.name,old=len(old),new=len(new['events']),official=len(burst['burst_times']),
                check_false_rate_per_min=new['summary']['check_false_rate_per_min'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--utsa',required=True);p.add_argument('--demo',required=True)
    p.add_argument('--compat',required=True);p.add_argument('--options',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    write(out/'config_v41.json',detector_v41.CONFIG)
    write(out/'run_status.json',dict(state='running'))
    results=analyze(a.utsa,out)
    all_match=[];failures=[];cases=[]
    dev=json.loads((Path(__file__).parent/'annotations_dev.json').read_text())['windows']
    u=json.loads((Path(__file__).parent/'U_REVIEW.json').read_text())['windows']
    for rec in results:
        name=rec['recording'];new=json.loads((out/'recordings'/name/'v41_events.json').read_text())
        old=json.loads((Path(a.utsa)/'recordings'/name/'v4_events.json').read_text())
        with np.load(Path(a.utsa)/'recordings'/name/'v4_traces.npz') as z:
            counts=z['counts_uint8'];t=z['t'];occ=z['occ']
        for w in dev+u:
            if w['recording']==name:
                for method,events in [('v4',old),('v41',new)]:
                    all_match.append(dict(window=w['window_id'],method=method,**matching.match_window(w,events)))
                if w['window_id'].startswith('U'):
                    plot(out/'recordings'/name/w['window_id'],counts,t,occ,old,new,w['start_s'],w['end_s'],
                         name+' '+w['window_id'],'Canali attivi')
    write(out/'matching_development.json',dict(status='development/regression only; U already exposed',results=all_match))
    totals={m:matching.aggregate([r for r in all_match if r['method']==m]) for m in ('v4','v41')}
    write(out/'matching_totals.json',totals)
    try:
        provenance=json.loads((Path(a.demo)/'provenance.json').read_text())
        if digest(provenance['spikes_path'])!=provenance['spikes_sha256']:raise ValueError('Changed reference')
        if digest(provenance['options_path'])!=provenance['options_sha256']:raise ValueError('Changed reference options')
        cases.append(real_case(provenance['spikes_path'],provenance['options_path'],250.,out/'demo2','Demo 2 reale'))
    except Exception:failures.append(dict(case='Demo2',error=traceback.format_exc()))
    for task in ('001','008'):
        try:cases.append(simulation_case(Path(a.compat)/'tasks'/task,out/('simulazione_'+task),a.options))
        except Exception:failures.append(dict(case='simulation_'+task,error=traceback.format_exc()))
    write(out/'cases.json',cases);write(out/'failures.json',failures)
    status='complete' if not failures else 'partial'
    write(out/'run_status.json',dict(state=status,utsa=len(results),cases=len(cases),failures=len(failures)))
    text=['# v4.1: correzione di attivita e refrattario per episodio','',
          'V4 resta congelato. V4.1 e una nuova ipotesi, verificata su casi di sviluppo gia osservati.',
          'Nessuna simulazione, inferenza o training nuovo. Counts cached saturati a255 preservano esattamente counts>0.',
          'Il refrattario non e una pausa fissa lunga: raggruppa supporti sovrapposti senza calo sotto80% del picco minore.',
          'Riarmo anche per calo di occupazione sotto60% del picco minore per0.2s: protegge pause nascoste dallo smoothing (T09).',
          'Gate z>0, >=2 canali entro0.3s e rumore minimo1canale; soglia surrogate ricalibrata sulla stessa regola.',
          'Prima bozza reset50% univa due eventi U15; scelta80% e una revisione dichiarata su dati di sviluppo.',
          'Controllare fusioni, eventi persi e soglie; i risultati NON sono validazione indipendente.', '',
          '| Registrazione | v4 | v4.1 | Check nullo/min |','|---|---:|---:|---:|']
    for r in results:text.append(f"| {r['recording']} | {r['old_events']} | {r['new_events']} | {r['check_false_rate_per_min']:.3f} |")
    for r in cases:text.append(f"| {r['case']} | {r['old']} | {r['new']} | {r['check_false_rate_per_min']:.3f} |")
    text+=['','Matching categorie (non percentuale globale):',json.dumps(totals),
           '','Aprire demo2/traccia_completa.png, simulazione_001/traccia_completa.png, '
           'simulazione_008/traccia_completa.png e recordings/*/Uxx.png. Tutte anche SVG.',
           'I marcatori misurano il massimo di occupazione smussata, non il picco del rate. '
           'Le larghezze sono operative, NON feature ufficiali del posterior.']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    return 0 if status=='complete' else 3


if __name__=='__main__':raise SystemExit(main())
