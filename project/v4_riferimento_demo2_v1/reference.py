"""Frozen v4 on the real author Demo 2 reference; no simulations or training."""
import argparse
import csv
import pickle
import traceback
from pathlib import Path
import numpy as np
from core import write,digest
from run import official,source_rates,frame_features
import detector_v4


def prepare(spikes, requested=250.):
    if not isinstance(spikes,dict) or 'exc_spikes' not in spikes:
        raise ValueError('Reference must be seconds-based spike dictionary with exc_spikes')
    declared=spikes.get('t_end')
    duration=min(requested,float(declared)) if declared is not None else requested
    if duration<=30:raise ValueError('Reference too short for frozen surrogate shifts')
    units=spikes['exc_spikes']
    if not isinstance(units,dict) or not units:raise ValueError('No reference channels')
    trains=[];removed=0
    for unit in sorted(units,key=str):
        a=np.asarray(units[unit],float)
        if a.ndim!=1 or not np.isfinite(a).all() or (a<0).any():raise ValueError('Invalid reference spike seconds')
        removed+=int((a>=duration).sum())
        trains.append(np.sort(a[a<duration]))
    return {'exc_spikes':dict(enumerate(trains)),'t_end':duration},trains,dict(
        requested_duration_s=requested,declared_duration_s=declared,actual_duration_s=duration,
        removed_after_window=removed,channels=len(trains),total_spikes=sum(map(len,trains)),
        crop_policy='First min(requested,declared) seconds; absent declared uses explicit 250s window, not last spike')


def analyze(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with Path(args.spikes).open('rb') as f:spikes=pickle.load(f)
    data,trains,info=prepare(spikes,args.duration)
    with Path(args.options).open('rb') as f:options=pickle.load(f)
    # Original reference convention: all MEA channels are represented as exc.
    # The saved options determine population averaging; missing inh is recorded.
    info.update(spikes_path=str(Path(args.spikes).resolve()),spikes_sha256=digest(args.spikes),
                options_path=str(Path(args.options).resolve()),options_sha256=digest(args.options),
                detector_sha256=digest(Path(__file__).parent/'detector_v4.py'),
                detector_config=detector_v4.CONFIG,options_pop_sampler=options['params_analysis']['pop_sampler'])
    write(out/'provenance.json',info)
    ss=official();t,rate,burst,kwargs=source_rates(data,options,ss)
    v4=detector_v4.detect(trains,data['t_end'])
    write(out/'v4_events.json',v4['events']);write(out/'v4_summary.json',v4['summary'])
    write(out/'official.json',dict(peaks=burst['burst_times'],features=frame_features(burst,ss),
                                settings=kwargs,negative_rate_samples=int((rate<0).sum())))
    np.savez_compressed(out/'traces.npz',t=t,rate=rate,occupancy_t=v4['t'],occupancy=v4['occ'],envelope=v4['z'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels=out/'finestre';panels.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,1,figsize=(14,6),sharex=True)
    axes[0].plot(t,rate,color='black',lw=.6)
    for p in burst['burst_times']:axes[0].axvline(p,color='blue',lw=.8,alpha=.6)
    for e in v4['events']:axes[0].axvline(e['peak_s'],color='crimson',lw=.8,alpha=.6)
    axes[0].set_ylabel('Rate (Hz)');axes[0].set_title('Riferimento Demo 2 | blu: AutoMIND, rosso: v4')
    axes[1].plot(v4['t'],v4['occ'],lw=.7,label='Canali attivi / 100 ms')
    axes[1].plot(v4['t'],v4['z'],lw=.7,label='Inviluppo v4')
    axes[1].legend();axes[1].set_xlabel('Tempo (s)');fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/('traccia_completa.'+ext),dpi=150)
    plt.close(fig)
    annotations=[];counts=[]
    for i,a in enumerate(np.arange(0,data['t_end'],25.)):
        b=min(a+25,data['t_end']);window=f'D{i+1:02d}'
        anns=dict(window=window,start_s=a,end_s=b,count='',peak_times_s='',uncertain='',notes='')
        annotations.append(anns)
        local_v4=[e for e in v4['events'] if a<=e['peak_s']<b]
        local_off=[p for p in burst['burst_times'] if a<=p<b]
        counts.append(dict(window=window,start_s=a,end_s=b,v4_peak_count=len(local_v4),
                           official_peak_count=len(local_off),v4_peak_times_s=[e['peak_s'] for e in local_v4],
                           official_peak_times_s=local_off))
        for marked in (False,True):
            fig,axes=plt.subplots(3,1,figsize=(14,8),sharex=True)
            mask=(t>=a)&(t<b);axes[0].plot(t[mask],rate[mask],color='black',lw=.7)
            if marked:
                for p in local_off:axes[0].axvline(p,color='blue',alpha=.6)
                for e in v4['events']:
                    if e['start_s']<b and e['end_s']>a:
                        axes[0].axvspan(max(a,e['start_s']),min(b,e['end_s']),color='crimson',alpha=.12)
                        if a<=e['peak_s']<b:axes[0].axvline(e['peak_s'],color='crimson',alpha=.6)
            for ch,train in enumerate(trains):
                local=train[(train>=a)&(train<b)]
                axes[1].vlines(local,ch-.35,ch+.35,color='black',lw=.4)
            axes[1].set_ylim(-1,len(trains));axes[1].set_ylabel('Canale')
            m=(v4['t']>=a)&(v4['t']<b);axes[2].plot(v4['t'][m],v4['occ'][m],lw=.8)
            axes[2].set_ylabel('Canali attivi');axes[0].set_ylabel('Rate (Hz)')
            axes[2].set_xlabel('Tempo assoluto (s)');axes[2].set_xlim(a,b)
            title=window+(' | AutoMIND blu; v4 rosso' if marked else ' | annotazione senza marcatori')
            axes[0].set_title(title);fig.tight_layout()
            stem=window+('_con_rilevazioni' if marked else '_da_annotare')
            for ext in ('png','svg'):fig.savefig(panels/(stem+'.'+ext),dpi=150)
            plt.close(fig)
    with (out/'ANNOTAZIONI.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(annotations[0]));w.writeheader();w.writerows(annotations)
    write(out/'conteggi_finestre.json',counts)
    gallery='<html><meta charset="utf-8"><h1>Demo 2: annotare prima di aprire i confronti</h1>'
    for r in annotations:
        name=r['window'];gallery+=f'<h2>{name}</h2><img style="width:100%" src="finestre/{name}_da_annotare.png">'
        gallery+=f'<details><summary>Mostra rilevazioni</summary><img style="width:100%" src="finestre/{name}_con_rilevazioni.png"></details>'
    (out/'APRI_QUI.html').write_text(gallery+'</html>',encoding='utf-8')
    (out/'REPORT.md').write_text('# v4 sul riferimento sperimentale Demo 2\n\n'
        f"Durata analizzata: {data['t_end']} s; canali: {len(trains)}; "
        f"eventi v4: {len(v4['events'])}; picchi AutoMIND: {len(burst['burst_times'])}.\n\n"
        'Riferimento reale caricato dal percorso in provenance.json; v4 invariato. '
        'Se usata la copia 200.1 s, la durata e esplicitamente ridotta: non e la registrazione completa.\n\n'
        'AutoMIND e un confronto, NON ground truth. Per dichiarare recupero completo e assenza '
        'di falsi positivi servono annotazioni visive dei raster e del rate. Aprire APRI_QUI.html, '
        'annotare tutte le finestre in ANNOTAZIONI.csv; poi aprire i confronti. Eventi ai bordi '
        'si possono vedere in due pannelli, ma i conteggi assegnano ogni picco una sola volta.\n\n'
        'Nessun riaddestramento, inferenza o simulazione. Eventi v4 non implicano feature equivalenti '
        'al training AutoMIND. I tassi delle surrogate non sono falsi positivi misurati sul riferimento.\n',encoding='utf-8')
    write(out/'run_status.json',dict(state='complete',v4_events=len(v4['events']),
                                   official_events=len(burst['burst_times']),annotated=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--spikes',required=True);p.add_argument('--options',required=True)
    p.add_argument('--out',required=True);p.add_argument('--duration',type=float,default=250.)
    a=p.parse_args()
    try:analyze(a)
    except Exception:
        Path(a.out).mkdir(parents=True,exist_ok=True)
        write(Path(a.out)/'run_status.json',dict(state='failed',error=traceback.format_exc()));raise


if __name__=='__main__':main()
