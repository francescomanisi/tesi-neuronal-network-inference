"""Targeted counterexample audit; annotations must precede method comparison."""
import argparse
import concurrent.futures as cf
import copy
import csv
import hashlib
import html
import json
import pickle
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path
import numpy as np
from core import write
import experiment as sources
import coherence as co
import procedura as pr
from fatt_run import frame,official,parse_raw,source_rates
from audit import compare_frames,numerical_control

HERE=Path(__file__).resolve().parent
SIMS=['B033','B197','B293','B048','B091','B283']
REALS=['UTSA00','UTSA06','I23252_01','I23252_04']
STOP=False


def stable(key):return hashlib.sha256(key.encode()).hexdigest()


def starts(duration):
    return list(np.arange(20.,duration-40.+1e-6,20.))


def choose_real(duration,windows,key):
    options=[s for s in starts(duration) if not any(s<w['end_s']+10 and s+20>w['start_s']-10 for w in windows)]
    if not options:raise ValueError('No unused interior window')
    return min(options,key=lambda s:stable(key+'/'+str(s)))


def choose_sim(item):
    c=item['cached']['native'];a=c['official']['peaks_s'];b=c['v42']['peaks_s']
    def key(s):
        na=sum(s<=v<s+20 for v in a);nb=sum(s<=v<s+20 for v in b)
        return (-abs(na-nb),-max(na,nb),stable(item['id']+'/'+str(s)))
    return min(starts(200.1),key=key)


def plan(base,source,options,mk1):
    tasks=sources.make_plan(base,source,options,mk1);byid={t['id']:t for t in tasks}
    selected=[]
    for k in SIMS:
        item=copy.deepcopy(byid[k]);item['window_start_s']=choose_sim(item);selected.append(item)
    selected += [copy.deepcopy(byid[k]) for k in REALS]
    item=copy.deepcopy(byid['DEMO2']);item['window_start_s']=100.;selected.append(item)
    for i,k in enumerate(['NULL_tonic','NULL_single_channel']):
        item=copy.deepcopy(byid[k]);item.update(seed=20261030+i,window_start_s=40.);selected.append(item)
    selected.sort(key=lambda t:stable('mask20261016/'+t['id']))
    for i,t in enumerate(selected):t['blind_id']='A%02d'%(i+1)
    if len(selected)!=13:raise ValueError('Expected13 cases')
    return selected


def load(item):
    if item['kind']=='simulation':
        spikes,excluded=parse_raw(item['source'])
        if excluded:raise ValueError(excluded)
        with Path(item['options']).open('rb') as f:opts=pickle.load(f)
        ss=official();t,rate,burst,kwargs=source_rates(spikes,opts,ss)
        pops=opts['params_analysis']['pop_sampler']
        trains=[tr for pop,units in spikes.items() if pop!='t_end' and pop.split('_')[0] in pops for tr in units.values()]
        with Path(item['source']).open('rb') as f:raw_params=pickle.load(f)[0]
        params_repr={str(g):{str(k):repr(v) for k,v in values.items()} if isinstance(values,dict) else repr(values) for g,values in raw_params.items()}
        return 'native',trains,spikes['t_end'],t,rate,burst,kwargs,ss,co.ANALYSIS_SEED,dict(
            observation='native saved populations, original analysis sampler',source=item['source'],params_repr=params_repr,
            relation_to_training='resimulation from a training-row parameter set; this audit does not certify identity with original CSV trajectory')
    views=sources.demo_view(item) if item['kind']=='demo' else sources.real_view(item)
    return next(views)


def render(path,case,rate,fs,counts,start,marked=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lo=max(0.,start-2);hi=min(len(rate)/fs,start+22)
    t=np.arange(len(rate))/fs;i=int(lo/.1);j=min(counts.shape[1],int(np.ceil(hi/.1)))
    fig,ax=plt.subplots(3,1,figsize=(13,8),sharex=True,gridspec_kw={'height_ratios':[1,1.4,.8]})
    m=(t>=lo)&(t<hi);ax[0].plot(t[m],rate[m],c='black',lw=.6);ax[0].set_ylabel('Rate di popolazione')
    ax[1].imshow(counts[:,i:j]>0,origin='lower',aspect='auto',interpolation='nearest',cmap='Greys',extent=(i*.1,j*.1,0,len(counts)))
    ax[1].set_ylabel('Canali/unita attivi\nper bin100ms')
    tt=(np.arange(counts.shape[1])+.5)*.1;mm=(tt>=lo)&(tt<hi)
    ax[2].step(tt[mm],(counts>0).sum(0)[mm],where='mid',lw=.9,c='black');ax[2].set_ylabel('Numero canali\nattivi /100ms')
    for a in ax:
        a.axvspan(lo,start,color='gray',alpha=.16);a.axvspan(start+20,hi,color='gray',alpha=.16)
    if marked:
        for method,color in [('official','#888888'),('v42','#2871b8')]:
            for p in marked[method]:
                if lo<=p<hi:ax[0].axvline(p,c=color,lw=.9,alpha=.8)
    ax[2].set_xlabel('Tempo assoluto (s)');ax[2].set_xlim(lo,hi)
    fig.suptitle(case+' | annotare la zona centrale non grigia'+(' | grigio AutoMIND, blu v4.2' if marked else ''),fontsize=11)
    fig.text(.01,.005,'Il contesto grigio aiuta a riconoscere eventi troncati. Nessun numero atteso viene suggerito.',fontsize=8)
    fig.tight_layout(rect=(0,.025,1,.94));fig.savefig(path,dpi=120);plt.close(fig)


def worker(item,out):
    import detector_v2,detector_v42
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    view,trains,d,t,rate,burst,kwargs,ss,seed,provenance=load(item)
    start=item.get('window_start_s')
    if start is None:start=choose_real(d,item.get('windows',[]),item['id'])
    fs=1/float(t[1]-t[0]);noise=co.analysis_noise(len(rate),seed)
    off=frame(burst,ss);rb=co.burst_from_indices(rate,fs,np.round(np.asarray(burst['burst_times'])*fs).astype(int),kwargs,ss,noise)
    ctrl=numerical_control(burst,rb,off,frame(rb,ss))
    if not ctrl['passed']:raise ValueError('Official numerical control failed')
    counts=detector_v2.bin_counts(trains,d,.1);det=detector_v42.detect_counts(counts,d)
    idx,why=pr.anchor_indices_v2(det['events'],rate,fs,kwargs['burst_wlen'],noise)
    vf=frame(co.burst_from_indices(rate,fs,idx,kwargs,ss,noise),ss)
    cache=None
    if item['kind']=='simulation':
        old=item['cached']['native'];cache=dict(official=compare_frames(old['official'],off),v42=compare_frames(old['v42'],vf))
        if not all(c['passed'] for c in cache.values()):raise ValueError('Frozen cache reproduction failed')
    marked=dict(official=off['peaks_s'],v42=vf['peaks_s'])
    render(out/'blind.png',item['blind_id'],rate,fs,counts,start)
    render(out/'marked.png',item['blind_id'],rate,fs,counts,start,marked)
    window_counts={k:sum(start<=v<start+20 for v in vv) for k,vv in marked.items()}
    write(out/'result.json',dict(blind_id=item['blind_id'],task=item['id'],kind=item['kind'],view=view,
        start_s=start,end_s=start+20,duration_s=d,source=item.get('source'),provenance=provenance,
        full_recording_frames=dict(official=off,v42=vf),window_counts=window_counts,
        internal_control=ctrl,cache_control=cache,anchor_rejections=why,
        selection='Targeted synthetic disagreement/interior control or hash-selected real window; not random population evaluation'))


def finalize(out,rows,failures,items):
    import shutil
    blind=out/'DA_ANNOTARE';blind.mkdir(exist_ok=True)
    after=out/'DOPO_ANNOTAZIONE';after.mkdir(exist_ok=True)
    (blind/'ISTRUZIONI.txt').write_text(
        'Annota prima di aprire DOPO_ANNOTAZIONE o i file dei risultati.\n'
        'Conta gli episodi di rete nella zona centrale non grigia, usando il contesto.\n'
        'Un episodio richiede un aumento coordinato su piu canali rispetto al fondo.\n'
        'Distingui un episodio con piu massimi da episodi separati; se incerto scrivilo.\n'
        'Indica stato: episodi_distinti, sostenuta_modulata, tonica_asincrona, nessuno, incerto.\n'
        'CSV: numero_episodi, tempi_picchi_s separati da ;, intervalli_episodi_s opzionali,\n'
        'numero_massimi_interni opzionale, confidenza alta/media/bassa, note e bordi.\n'
        'Non inventare numeri per attivita ambigua: lascia vuoto e indica incerto.\n'
        'I tempi sono assoluti; per eventi gia in corso sul bordo annota troncato.\n'
        'Finestre mirate e sorgenti gia note: non e una validazione indipendente globale.\n',encoding='utf-8')
    fields=['finestra','inizio_s','fine_s','stato','numero_episodi','tempi_picchi_s','intervalli_episodi_s','numero_massimi_interni','confidenza','note']
    page=['<!doctype html><meta charset="utf-8"><title>Annotazioni senza marcatori</title><body style="font:17px sans-serif;max-width:1250px;margin:25px auto"><h1>Audit: annota prima del confronto</h1><p>Zona centrale20s; grigio=contesto. Distingui episodi, massimi interni e attivita sostenuta; ammetti incertezza.</p><p><a href="ISTRUZIONI.txt">Istruzioni</a> | <a href="ANNOTAZIONI.csv">Scheda da compilare</a></p>']
    compare=['<!doctype html><meta charset="utf-8"><title>Confronto dopo annotazione</title><body style="font:17px sans-serif;max-width:1250px;margin:25px auto"><h1>Aprire dopo aver fissato le annotazioni</h1>']
    with (blind/'ANNOTAZIONI.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in sorted(rows,key=lambda v:v['blind_id']):
            case=r['blind_id'];source=out/'tasks'/case
            shutil.copyfile(source/'blind.png',blind/(case+'.png'));shutil.copyfile(source/'marked.png',after/(case+'.png'))
            writer.writerow(dict(finestra=case,inizio_s=r['start_s'],fine_s=r['end_s']))
            page+=['<h2>'+case+'</h2><img style="width:100%" src="'+case+'.png">']
            compare+=['<h2>'+case+' / '+html.escape(r['task'])+'</h2><p>'+html.escape(str(r['window_counts']))+'</p><img style="width:100%" src="'+case+'.png">']
    (blind/'APRI_QUI.html').write_text('\n'.join(page)+'</body>',encoding='utf-8')
    (after/'APRI_QUI.html').write_text('\n'.join(compare)+'</body>',encoding='utf-8')
    with zipfile.ZipFile(out/'DA_ANNOTARE.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(blind.iterdir()):z.write(f,'DA_ANNOTARE/'+f.name)
    write(out/'RESULTS_PRIVATE.json',rows);write(out/'FAILURES.json',failures)
    ok=not failures and len(rows)==len(items)==13
    write(out/'run_status.json',dict(state='complete' if ok else 'partial',expected_cases=13,received_cases=len(rows),failures=len(failures)))
    (out/'REPORT.md').write_text('# Audit dei rilevatori\n\nAprire prima DA_ANNOTARE.zip. '
        'Non e ancora disponibile alcuna stima di accuratezza: manca il riferimento umano. '
        'I risultati dei metodi sono in DOPO_ANNOTAZIONE e RESULTS_PRIVATE.json.\n'
        '6 simulazioni mirate,4 finestre reali non sovrapposte alle U/N note,1 Demo2,2 controlli null. '
        'La selezione non permette inferenza globale o dimostrazione di regioni continue di theta.\n',encoding='utf-8')
    return ok


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--out',required=True)
    p.add_argument('--base');p.add_argument('--source');p.add_argument('--options');p.add_argument('--mk1')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--deadline-minutes',type=float,default=330)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.worker:worker(json.loads(Path(a.worker).read_text()),out);return 0
    global STOP
    def stop(*_):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    items=plan(Path(a.base),Path(a.source),Path(a.options),Path(a.mk1));write(out/'PLAN_PRIVATE.json',items)
    write(out/'run_status.json',dict(state='running'));deadline=time.monotonic()+a.deadline_minutes*60
    rows=[];failures=[]
    def one(item):
        if STOP or time.monotonic()>=deadline:return item,None,'not_started_deadline_or_signal'
        dest=out/'tasks'/item['blind_id'];dest.mkdir(parents=True,exist_ok=True);write(dest/'input.json',item)
        with (dest/'worker.log').open('w',encoding='utf-8') as log:
            try:rc=subprocess.run([sys.executable,'-B',str(HERE/'blind_audit.py'),'--worker',str(dest/'input.json'),'--out',str(dest)],stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(2400,deadline-time.monotonic()))).returncode
            except subprocess.TimeoutExpired:return item,None,'timeout'
        if rc:return item,None,'worker_exit_'+str(rc)
        return item,json.loads((dest/'result.json').read_text()),None
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in cf.as_completed([pool.submit(one,i) for i in items]):
            item,r,error=f.result()
            if error:failures.append(dict(case=item['blind_id'],reason=error))
            else:rows.append(r)
            write(out/'progress.json',dict(done=len(rows),failed=len(failures)))
    return 0 if finalize(out,rows,failures,items) else 3


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:traceback.print_exc();raise
