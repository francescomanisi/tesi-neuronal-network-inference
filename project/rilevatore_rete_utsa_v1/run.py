"""Read-only reanalysis of validated SpiQ inputs and frozen job outputs."""
import argparse
import csv
import hashlib
import json
import shutil
import tarfile
import traceback
from pathlib import Path
import numpy as np
from candidate import segment, heldout_windows, CONFIG
from spiq_io import read_meta, read_spikes

ARCHIVE='report_rilevatore_rete_utsa_da_condividere.tar.gz'
ROOT=Path(__file__).resolve().parent

def js(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def csvwrite(path,rows,fields):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def archive(out):
    target=out/ARCHIVE
    temp=out/(ARCHIVE+'.tmp')
    with tarfile.open(temp,'w:gz') as tar:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p not in [target,temp]:
                tar.add(p,arcname=str(p.relative_to(out)),recursive=False)
    temp.replace(target)

def panel(path,t,rate,trains,result,a,b,title,controls=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(13,8),sharex=True,gridspec_kw={'height_ratios':[2,3,1.5]})
    ix=(t>=a)&(t<b)
    axes[0].plot(t[ix],rate[ix],color='black',lw=.65)
    axes[0].set_ylabel('Rate AutoMIND\nscala locale')
    for ch,train in enumerate(trains):
        lo,hi=np.searchsorted(train,[a,b])
        axes[1].vlines(train[lo:hi],ch-.35,ch+.35,color='black',lw=.45)
    axes[1].set_ylabel('Canale (ordine SPK)')
    m=(result['t']>=a)&(result['t']<b)
    axes[2].step(result['t'][m],result['occupancy'][m],where='mid',color='black')
    axes[2].set_ylabel('Canali attivi\nin bin di 100 ms')
    axes[2].set_xlabel('Tempo assoluto (s)');axes[2].set_xlim(a,b)
    if controls is not None:
        axes[2].plot(result['t'][m],result['onset'][m],label='Soglia inizio',color='red')
        axes[2].plot(result['t'][m],result['offset'][m],label='Soglia prosecuzione',color='orange')
        for e in result['events']:
            if e['start_s']<b and e['end_s']>a:
                axes[0].axvspan(max(a,e['start_s']),min(b,e['end_s']),alpha=.2,color='green')
        peaks=[float(e['peak_s']) for e in controls if e['method']=='global_official' and a<=float(e['peak_s'])<b]
        for p in peaks:axes[0].axvline(p,color='blue',alpha=.65)
        axes[2].legend(loc='upper right')
        title+=' | verde: candidato; blu: controllo globale ufficiale'
    fig.suptitle(title,fontsize=10);fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(str(path)+'.png',dpi=130);fig.savefig(str(path)+'.svg');plt.close(fig)

def annotated_for(name,labels):
    return [v for v in labels if v['recording']==name]

def interval(label):
    return label.get('interval_s',label.get('window_s'))

def expected(label):
    if 'events' in label:return len(label['events'])
    if 'approximate_event_times_s' in label:return len(label['approximate_event_times_s'])
    return label.get('event_count',label.get('network_burst_count'))

def analyze(source,out):
    labels=json.loads((ROOT/'annotations.json').read_text(encoding='utf-8'))
    frozen=json.loads((ROOT/'frozen_report_hashes.json').read_text(encoding='utf-8'))
    js(out/'candidate_config.json',CONFIG)
    shutil.copyfile(ROOT/'annotations.json',out/'development_annotations.json')
    review=out/'DA_ANNOTARE';review.mkdir()
    sources=sorted((source/'recordings').glob('*/input.json'))
    if len(sources)!=8:raise ValueError('Expected exactly 8 recordings from job 144846')
    if (source/'slurm_job_id.txt').exists() and (source/'slurm_job_id.txt').read_text().strip().split(';')[0]!='144846':
        raise ValueError('Source is not frozen job 144846')
    results=[];failures=[];sheet=[];comparison=[];mapping=[];provenance={}
    for index,inputfile in enumerate(sources):
        name=inputfile.parent.name
        print('Analisi '+name,flush=True)
        rec=out/'recordings'/name;rec.mkdir(parents=True)
        try:
            for filename,sha in frozen[name].items():
                if digest(inputfile.parent/filename)!=sha:
                    raise ValueError('Frozen report file changed: '+filename)
            info=json.loads(inputfile.read_text());folder=Path(info['folder'])
            expected_files=set(info['source_hashes'])
            actual_files={'meta.toml'}|{str(p.relative_to(folder)) for p in (folder/'SPK').glob('spk_*.txt')}
            if {s.replace('\\','/') for s in expected_files}!={s.replace('\\','/') for s in actual_files}:
                raise ValueError('Spike file inventory changed')
            for rel,sha in info['source_hashes'].items():
                if digest(folder/rel)!=sha:raise ValueError('Input hash changed: '+rel)
            meta=read_meta(folder);trains,qc=read_spikes(folder,meta)
            if meta['duration_consistent'] is False or qc['problems']:raise ValueError('Input QC failure')
            result=segment(trains,meta['duration_s'])
            with np.load(inputfile.parent/'rate_trace.npz',allow_pickle=False) as z:
                t=z['t'];rate=z['rate']
            if t.shape!=rate.shape or not np.isfinite(rate).all() or not np.isfinite(t).all() or not (np.diff(t)>0).all():
                raise ValueError('Invalid frozen rate')
            with (inputfile.parent/'events.csv').open(encoding='utf-8') as f:
                controls=list(csv.DictReader(f))
            with (inputfile.parent/'windows_to_review.csv').open(encoding='utf-8') as f:
                oldwindows=list(csv.DictReader(f))
            excluded=[(float(w['start_s']),float(w['end_s'])) for w in oldwindows]
            dev=annotated_for(name,labels)
            excluded += [tuple(interval(w)) for w in dev]
            unseen=heldout_windows(meta['duration_s'],excluded)
            np.savez_compressed(rec/'participation.npz',**{k:result[k] for k in ['t','occupancy','onset','offset']})
            js(rec/'candidate_events.json',result['events'])
            js(rec/'input.json',info)
            shutil.copyfile(inputfile.parent/'events.csv',rec/'control_events.csv')
            for k,label in enumerate(dev):
                a,b=interval(label)
                counts={method:sum(e['method']==method and a<=float(e['peak_s'])<b for e in controls) for method in sorted(set(e['method'] for e in controls))}
                counts['candidate']=sum(a<=e['peak_s']<b for e in result['events'])
                comparison.append(dict(recording=name,start_s=a,end_s=b,user_count=expected(label),counts=counts,interpretation='development only; count agreement is not event matching'))
                panel(rec/f'development_{k}',t,rate,trains,result,a,b,name,controls)
            for k,(a,b) in enumerate(unseen):
                code='W%02d'%(index*2+k+1)
                panel(review/code,t,rate,trains,result,a,b,code+' | annotare senza risposte del rilevatore')
                mapping.append(dict(window_id=code,recording=name,start_s=a,end_s=b))
                sheet.append(dict(window_id=code,network_burst_count='',approximate_peaks_s='',uncertain='',notes=''))
            provenance[name]={p.name:digest(p) for p in [inputfile,inputfile.parent/'rate_trace.npz',inputfile.parent/'events.csv',inputfile.parent/'windows_to_review.csv']}
            results.append(dict(recording=name,state='completed',candidate_count=len(result['events']),active_channels=result['active_channels'],total_channels=result['total_channels'],official_rate_negative_samples=int((rate<0).sum()),morphology='not recalculated; previous negative-rate issue unresolved'))
        except Exception:
            error=traceback.format_exc();js(rec/'error.json',{'traceback':error});failures.append(dict(recording=name,error=error))
        js(out/'results.json',results);js(out/'failures.json',failures)
    csvwrite(review/'RISPOSTE.csv',sheet,['window_id','network_burst_count','approximate_peaks_s','uncertain','notes'])
    (review/'LEGGIMI.txt').write_text('Apri i PNG W01-W16. Per ogni finestra indica numero di burst di rete e tempi approssimativi; 0 se nessuno, incerto se ambiguo. Non occorre precisione al centesimo. La partecipazione e il rate hanno scale locali. Valuta prima rate e raster; partecipazione di canali non equivale da sola a sincronia. Non aprire le cartelle dei risultati prima di annotare. Invia RISPOSTE.csv oppure una sola lista W01: ... W02: ...\n',encoding='utf-8')
    js(out/'review_mapping.json',mapping);js(out/'development_comparison.json',comparison);js(out/'source_hashes.json',provenance)
    text=['# Rilevatore UTSA: candidato esplorativo','',f'Registrazioni complete: {len(results)}/8. Errori tecnici: {len(failures)}.','Nessuna nuova simulazione, nessun posterior. Parametri fissi, nessuna ricerca automatica.',
          'Aprire prima DA_ANNOTARE e compilare una sola scheda RISPOSTE.csv. Le finestre sono temporalmente separate dallo sviluppo, non repliche biologiche indipendenti.',
          'I confronti con annotazioni precedenti sono di sviluppo, non stime di accuratezza. Non scegliere soglie dopo aver letto le nuove annotazioni e chiamarle validate.',
          'Il candidato usa occupazione multicanale in 100 ms rispetto al fondo locale di 60 s. Le durate sono segmentazioni operative, NON burst_width AutoMIND e NON vanno inviate al posterior originale.',
          'Rate AutoMIND e controlli precedenti invariati. Il problema dei rate negativi nella morfologia resta aperto; nessun clipping.',
          'Limiti: fondo influenzabile da bursting denso, binning e canali attivi dipendenti dalla registrazione; nessuna correzione formale per sincronia casuale. Non detector validato.', '', '## Conteggi nelle sole finestre di sviluppo']
    for row in comparison:text.append(str(row))
    (out/'REPORT.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    js(out/'run_status.json',dict(state='complete' if not failures else 'partial_or_failed',completed=len(results),failed=len(failures)))
    return 3 if failures else 0

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    source=Path(args.source).resolve();out=Path(args.out).resolve()
    if source==out or source in out.parents or out in source.parents:raise ValueError('Output must be separate from source')
    out.mkdir(parents=True,exist_ok=True)
    js(out/'run_status.json',{'state':'running','source':str(source)})
    rc=1
    try:rc=analyze(source,out)
    except Exception:js(out/'fatal_error.json',{'traceback':traceback.format_exc()});js(out/'run_status.json',{'state':'failed'})
    finally:js(out/'python_exit.json',{'exit_code':rc})
    return rc

if __name__=='__main__':raise SystemExit(main())
