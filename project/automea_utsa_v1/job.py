import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import numpy as np
from engine import CLOCK,channel_events,summed_masks,network,interval_rows
from spiq_io import read_meta,read_spikes
from candidate_v1 import segment
from charts import panel,overview

ROOT=Path(__file__).resolve().parent
ARCHIVE='report_automea_utsa_da_condividere.tar.gz'

def js(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def readcsv(path):
    with Path(path).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def writecsv(path,rows,fields):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
def archive(out):
    target=out/ARCHIVE;temp=out/(ARCHIVE+'.tmp')
    with tarfile.open(temp,'w:gz') as tar:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p not in [target,temp]:tar.add(p,arcname=str(p.relative_to(out)),recursive=False)
    temp.replace(target)

def descriptive(events,duration):
    valid=[e for e in events if e.get('status','ok')=='ok' and e.get('end_s') is not None]
    durations=[e['end_s']-e['start_s'] for e in valid if not e.get('left_censored',False) and not e.get('right_censored',False)]
    peaks=sorted(e['peak_s'] for e in valid if e.get('peak_s') is not None)
    ibi=np.diff(peaks)
    return dict(count=len(events),events_per_minute=len(events)/(duration/60),
                median_duration_s=float(np.median(durations)) if durations else None,
                mean_peak_interval_s=float(np.mean(ibi)) if len(ibi) else None,
                peak_interval_cv=float(np.std(ibi)/np.mean(ibi)) if len(ibi)>=2 and np.mean(ibi)>0 else None,
                note='Descriptive only; NOT AutoMIND feature definitions. Duration excludes censored intervals.')

def new_windows(duration,excluded):
    chosen=[]
    for a in [450.,1350.]+list(np.arange(200.,duration-20,100.)):
        b=a+20
        if b<=duration and not any(a<y and b>x for x,y in excluded+chosen):chosen.append((a,b))
        if len(chosen)==2:return chosen
    raise ValueError('Cannot reserve two unseen windows')

def analyze_record(source,output,name,index):
    out=output/'recordings'/name;out.mkdir(parents=True,exist_ok=True)
    src=source/'recordings'/name
    js(out/'status.json',{'state':'running'})
    hashes=json.loads((ROOT/'frozen_report_hashes.json').read_text())[name]
    for filename,sha in hashes.items():
        if digest(src/filename)!=sha:raise ValueError('Frozen prior report changed: '+filename)
    info=json.loads((src/'input.json').read_text());folder=Path(info['folder'])
    actual={str(p.relative_to(folder)).replace('\\','/') for p in (folder/'SPK').glob('spk_*.txt')}|{'meta.toml'}
    if actual!={p.replace('\\','/') for p in info['source_hashes']}:raise ValueError('Input file list changed')
    for rel,sha in info['source_hashes'].items():
        if digest(folder/rel)!=sha:raise ValueError('Input hash changed '+rel)
    meta=read_meta(folder);trains,qc=read_spikes(folder,meta);duration=meta['duration_s']
    if qc['problems'] or meta['duration_consistent'] is False:raise ValueError('SpiQ input QC failed')
    with np.load(src/'rate_trace.npz',allow_pickle=False) as z:t=z['t'];rate=z['rate']
    if not np.isfinite(rate).all() or t.shape!=rate.shape:raise ValueError('Invalid prior rate')
    active=[k for k,x in enumerate(trains) if len(x)/duration>.1]
    print(name+': channel Max Interval',flush=True)
    rev,bur,conversion=channel_events(trains,duration)
    js(out/'channel_events_ticks.json',{'clock_hz':CLOCK,'reverbs':rev,'bursts':bur})
    js(out/'input.json',info)
    settings={'source_fs':meta['fs'],'clock_hz':CLOCK,'duration_s':duration,'active_channels':active,
              'active_definition':'spikes / full duration > 0.1 Hz, upstream definition',
              'conversion':conversion,'ml_used':False,'network':{}}
    methods={}
    for kind,intervals in [('reverbs',rev),('bursts',bur)]:
        counts=summed_masks(intervals,int(np.ceil(duration*CLOCK)))
        # Occupancy min/max per 10 ms for diagnostics, no changes to detection grid.
        stride=100;pad=(-len(counts))%stride
        blocks=np.pad(counts,(0,pad)).reshape(-1,stride)
        np.savez_compressed(out/(kind+'_network_counts_10ms.npz'),maximum=blocks.max(axis=1),minimum=blocks.min(axis=1),bin_s=.01,last_bin_padded_samples=pad)
        for label,fixed,fractions in [('source',False,(None,None)),('edgefix',True,(None,None)),('sensitivity',True,(.2,.1))]:
            key=kind+'_'+label
            print(name+': '+key,flush=True)
            found,params=network(counts,len(active),fixed,*fractions)
            methods[key]=interval_rows(found,counts,duration)
            settings['network'][key]=params
            js(out/(key+'.json'),methods[key])
        del counts,blocks
    v1=segment(trains,duration)
    methods['candidate_v1']=v1['events']
    controls=readcsv(src/'events.csv')
    methods['AutoMIND_global']=[dict(start_s=float(e['peak_s']),end_s=float(e['peak_s']),peak_s=float(e['peak_s'])) for e in controls if e['method']=='global_official']
    js(out/'effective_settings.json',settings);js(out/'methods.json',methods)
    overview(out/'overview',t,rate,methods,name)
    old=[x for x in json.loads((ROOT/'review_mapping.json').read_text()) if x['recording']==name]
    labels={x['window_id']:x for x in json.loads((ROOT/'annotations.json').read_text())['windows']}
    comparisons=[]
    for w in old:
        a,b=w['start_s'],w['end_s']
        panel(out/('reviewed_'+w['window_id']),t,rate,trains,a,b,w['window_id']+' - '+name,methods)
        row={'window_id':w['window_id'],'start_s':a,'end_s':b,'counts':{},'user_annotation':labels.get(w['window_id'])}
        for key,events in methods.items():
            row['counts'][key]={'peak_inside':sum(e.get('peak_s') is not None and a<=e['peak_s']<b for e in events),
                                'overlaps':sum(e.get('end_s') is not None and e['start_s']<b and e['end_s']>=a for e in events)}
        comparisons.append(row)
    previous=readcsv(src/'windows_to_review.csv')
    excluded=[(float(w['start_s']),float(w['end_s'])) for w in previous]+[(w['start_s'],w['end_s']) for w in old]
    reserved=new_windows(duration,excluded);mapping=[]
    blind=output/'NUOVE_FINESTRE';blind.mkdir(exist_ok=True)
    for k,(a,b) in enumerate(reserved):
        code='A%02d'%(index*2+k+1)
        panel(blind/code,t,rate,trains,a,b,code+' - revisione senza decisioni algoritmiche')
        mapping.append(dict(window_id=code,recording=name,start_s=a,end_s=b))
    js(out/'review_mapping.json',mapping);js(out/'comparison.json',comparisons)
    js(out/'descriptive_statistics.json',{key:descriptive(events,duration) for key,events in methods.items() if key!='AutoMIND_global'})
    summary=dict(recording=name,state='complete',total_spikes=qc['n_spikes'],active_channels=len(active),
                 counts={k:len(v) for k,v in methods.items()},upstream_incomplete={k:sum(e.get('status')=='upstream_unclosed_interval' for e in v) for k,v in methods.items()})
    js(out/'status.json',summary)

def run_all(source,out):
    if len(list((source/'recordings').glob('*/input.json')))!=8:raise ValueError('Expected frozen eight recordings')
    out.mkdir(parents=True,exist_ok=True);js(out/'run_status.json',{'state':'running'})
    for f in ['annotations.json','review_mapping.json','upstream_provenance.json','PROTOCOLLO.md']:shutil.copyfile(ROOT/f,out/f)
    results=[];comparisons=[];mapping=[]
    for i,p in enumerate(sorted((source/'recordings').glob('*/input.json'))):
        name=p.parent.name;rec=out/'recordings'/name;rec.mkdir(parents=True,exist_ok=True)
        start=time.monotonic()
        with (rec/'worker.log').open('w',encoding='utf-8') as log:
            try:
                proc=subprocess.run([sys.executable,'-B',str(ROOT/'job.py'),'--source',str(source),'--out',str(out),'--record',name,'--index',str(i)],stdout=log,stderr=subprocess.STDOUT,timeout=1800)
                if proc.returncode:js(rec/'status.json',{'recording':name,'state':'failed','exit_code':proc.returncode})
            except subprocess.TimeoutExpired:js(rec/'status.json',{'recording':name,'state':'timeout','limit_s':1800})
        status=json.loads((rec/'status.json').read_text());status['elapsed_s']=round(time.monotonic()-start,2);results.append(status)
        for filename,target in [('comparison.json',comparisons),('review_mapping.json',mapping)]:
            if (rec/filename).exists():target.extend(json.loads((rec/filename).read_text()))
        js(out/'results.json',results)
    js(out/'comparison.json',comparisons);js(out/'new_review_mapping.json',mapping)
    blind=out/'NUOVE_FINESTRE';blind.mkdir(exist_ok=True)
    writecsv(blind/'RISPOSTE.csv',[dict(window_id=w['window_id'],count='',peaks_s='',uncertain='',notes='') for w in mapping],['window_id','count','peaks_s','uncertain','notes'])
    for folder,images in [(blind,sorted(blind.glob('A*.png')))]:
        html='<meta charset="utf-8"><title>AutoMEA: nuove finestre</title><h1>Annotare senza vedere i risultati dei metodi</h1><p>Conteggio e tempi approssimativi; nessuno/incerto ammessi. Segnalare bordi. Non applicare soglie del detector alla revisione.</p>'
        for image in images:html+='<h2>'+image.stem+'</h2><img style="width:100%" src="'+image.name+'">'
        (folder/'APRI_QUI.html').write_text(html,encoding='utf-8')
    failures=[x for x in results if x['state']!='complete']
    text=['# AutoMEA UTSA - Max Interval default, NO modello neurale',f'Registrazioni complete: {8-len(failures)}/8.',
          'source = metodi originali congelati. edgefix = correzioni esplicite primo evento/fine traccia. sensitivity = stesse correzioni, partecipazione 20%/10% dei canali attivi (esplorativa).',
          'reverbs e bursts sono due scale temporali differenti; non contare ogni reverberazione come burst separato per definizione.',
          'Annotazioni W01-W16 gia esposte: confronto descrittivo, non accuratezza indipendente. Guardare sia intervalli sia raster, non solo conteggi.',
          'Nessuna modifica SpiQ, nessun training o posterior. Durate AutoMEA non equivalenti ad AutoMIND. Rate negativi e morfologia non corretti.',
          'Aprire recordings/*/reviewed_Wxx.png per il confronto; NUOVE_FINESTRE per eventuale verifica successiva. Tutte le figure anche SVG.']
    text+=['\n'+json.dumps(x) for x in results]
    (out/'REPORT.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    js(out/'run_status.json',{'state':'complete' if not failures else 'partial_or_failed','completed':8-len(failures),'failed':len(failures)})
    return 3 if failures else 0

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--out',required=True);ap.add_argument('--record');ap.add_argument('--index',type=int,default=0);a=ap.parse_args()
    src=Path(a.source).resolve();out=Path(a.out).resolve()
    if src==out or src in out.parents or out in src.parents:raise ValueError('Source and output must be disjoint')
    if a.record:
        if Path(a.record).name!=a.record:raise ValueError('Invalid record name')
        analyze_record(src,out,a.record,a.index);return 0
    return run_all(src,out)

if __name__=='__main__':raise SystemExit(main())
