"""Independent paper-criteria comparison on exactly the previous input panel."""
import argparse
import concurrent.futures as cf
import html
import json
import os
import pickle
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from core import write,digest
import coherence as co
import procedura as pr
from fatt_run import frame
from audit import compare_frames,numerical_control
import experiment as inputs
import paper_detector as pd

HERE=Path(__file__).resolve().parent
STOP=False


def draw(out,label,y,author_rate,fs,counts,result,official_times,windows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    duration=len(y)*pd.DT
    ranges=[('intera',0.,duration)]+[(w['window_id'],w['start_s'],w['end_s']) for w in windows]
    if not windows:
        centers=result['ratio80_codefloor']['peak_times_s']
        center=centers[0] if centers else float(np.argmax(y)*pd.DT)
        ranges += [('inizio',0.,min(30.,duration)),('dettaglio',max(0.,center-1),min(duration,center+4))]
    files=[];tp=np.arange(len(y))*pd.DT;ta=np.arange(len(author_rate))/fs
    for name,lo,hi in ranges:
        if lo>=duration:continue
        hi=min(hi,duration);fig,ax=plt.subplots(4,1,figsize=(13,9),sharex=True)
        m=(ta>=lo)&(ta<hi);ax[0].plot(ta[m],author_rate[m],lw=.6,c='gray');ax[0].set_ylabel('Rate AutoMIND\noriginale')
        m=(tp>=lo)&(tp<hi);ax[1].plot(tp[m],y[m],c='black',lw=.65)
        for method,color in [('ratio80_codefloor','#c12c37'),('ratio75_codefloor','#d68c19')]:
            ax[1].axhline(result[method]['threshold_native'],c=color,lw=.8,label=method)
        ax[1].set_ylabel('Conteggio binario\nsmussato / bin1ms');ax[1].legend(fontsize=7)
        a=int(lo/.1);b=min(counts.shape[1],int(np.ceil(hi/.1)))
        ax[2].imshow(counts[:,a:b]>0,origin='lower',aspect='auto',cmap='Greys',interpolation='nearest',extent=(a*.1,b*.1,0,len(counts)))
        ax[2].set_ylabel('Canali/unita attivi\nper bin100ms')
        names=['AutoMIND originale',*pd.VARIANTS.keys()]
        times=[official_times]+[result[k]['peak_times_s'] for k in pd.VARIANTS]
        for i,(nm,tt) in enumerate(zip(names,times)):
            pp=[v for v in tt if lo<=v<hi];ax[3].scatter(pp,[i]*len(pp),s=18)
        main=result['ratio80_codefloor']
        for row in main['subpeaks']:
            child=[v['peak_s'] for v in row['peaks'] if v['identity']=='secondary_candidate' and lo<=v['peak_s']<hi]
            if child:ax[3].scatter(child,[1.25]*len(child),s=16,marker='x',c='#7e409c')
        ax[3].set_yticks(range(len(names)),names,fontsize=7);ax[3].set_ylim(-.5,3.5)
        ax[3].set_xlim(lo,hi);ax[3].set_xlabel('Tempo (s)')
        fig.suptitle(label+' | '+name+'\n'+', '.join(k+':'+str(v['n_peaks']) for k,v in result.items()),fontsize=10)
        fig.text(.01,.005,'Croci viola: candidati secondari nella finestra del principale80. Finestra3s non significa durata del burst. Scala del rate diversa fra pannelli.',fontsize=8)
        fig.tight_layout(rect=(0,.025,1,.94));fn=name+'.png';fig.savefig(out/fn,dpi=110);plt.close(fig);files.append(fn)
    return files


def worker(item,dest):
    import detector_v2
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    if item['kind']=='simulation':
        with Path(item['options']).open('rb') as f:opts=pickle.load(f)
        views=inputs.simulate_views(item,opts)
    elif item['kind']=='demo':views=inputs.demo_view(item)
    else:views=inputs.real_view(item)
    rows=[]
    for view,trains,duration,t,rate,burst,kwargs,ss,seed,prov in views:
        out=dest/view;out.mkdir(exist_ok=True);fs=1/float(t[1]-t[0]);noise=co.analysis_noise(len(rate),seed)
        off=frame(burst,ss)
        rb=co.burst_from_indices(rate,fs,np.round(np.asarray(burst['burst_times'])*fs).astype(int),kwargs,ss,noise)
        ctrl=numerical_control(burst,rb,off,frame(rb,ss))
        if not ctrl['passed']:raise ValueError('Official numerical reconstruction failed')
        if item['kind']=='simulation' and not compare_frames(item['cached'][view]['official'],off)['passed']:
            raise ValueError('Official output changed from previous comparison')
        y,info=pd.population_trace(trains,duration);rr=pd.detect(y);counts=detector_v2.bin_counts(trains,duration,.1)
        for name,r in rr.items():
            events=[dict(start_s=p-.001,end_s=p+.001,peak_s=p) for p in r['peak_times_s']]
            idx,why=pr.anchor_indices_v2(events,rate,fs,kwargs['burst_wlen'],noise,pad_s=.05)
            r['author_rate_anchored']=frame(co.burst_from_indices(rate,fs,idx,kwargs,ss,noise),ss)
            r['anchor_rejections']=why;r['anchor_pad_s']=.05
        windows=[]
        for w in item.get('windows',[]):
            a,b=w['start_s'],w['end_s']
            windows.append(dict(window=w,official_peaks=sum(a<=v<b for v in off['peaks_s']),
                paper_peak_counts={k:sum(a<=v<b for v in r['peak_times_s']) for k,r in rr.items()}))
        files=draw(out,item['id']+'/'+view,y,rate,fs,counts,rr,off['peaks_s'],item.get('windows',[]))
        row=dict(task=item['id'],kind=item['kind'],view=view,source=item.get('source'),duration_s=duration,
            provenance=prov,paper_signal=info,official=off,paper=rr,internal_control=ctrl,windows=windows,figures=files,
            previous_v42=item['cached'][view]['v42'] if item['kind']=='simulation' else None,
            limitation='Development only; MATLAB port not certified bitwise. Local adaptive gate is not part of this experiment.')
        write(out/'result.json',row);rows.append(row)
    write(dest/'result.json',rows)


def finalize(out,rows,failures,tasks):
    figs=out/'FIGURE';figs.mkdir(exist_ok=True)
    md=['# Confronto con criteri paper/codice Trujillo-Gao','',
        'Prova indipendente dall\'ibrido. Nessun nuovo gate adattivo, training o simulazione.',
        'Tre varianti dichiarate; floor1 nativo e floor1Hz totale sono due scale diverse.',
        'Conteggi di principali distinti da picchi interni. Epoca3s non e durata.',
        'Le finestre e le simulazioni sono gia osservate: sviluppo, non validazione indipendente.','',
        '| Caso | Vista | AutoMIND | Paper80 floor codice | Codice75 | 80 floor1Hz totale |',
        '|---|---|---:|---:|---:|---:|']
    links=['<!doctype html><meta charset="utf-8"><title>Confronto paper</title><body style="font:16px sans-serif;max-width:1250px;margin:25px auto"><h1>Confronto criteri del paper</h1><p>Varianti75/80 e controllo della scala assoluta. Le croci sono candidati interni, non nuovi burst certificati. Non scegliere il metodo soltanto dal conteggio.</p>']
    windows=[]
    for r in sorted(rows,key=lambda q:(q['kind'],q['task'],q['view'])):
        md.append('| '+r['task']+' | '+r['view']+' | '+str(r['official']['n_peaks'])+' | '+' | '.join(str(r['paper'][k]['n_peaks']) for k in pd.VARIANTS)+' |')
        windows += [dict(task=r['task'],view=r['view'],**w) for w in r['windows']]
        links += ['<h2>'+html.escape(r['task']+'/'+r['view'])+'</h2>']
        for fn in r['figures']:
            url='../tasks/'+r['task']+'/'+r['view']+'/'+fn
            links+=['<p><a href="'+url+'">'+html.escape(fn)+'</a></p>']
            if fn!='intera.png':links+=['<img loading="lazy" style="width:100%" src="'+url+'">']
        links+=['<p><a href="../tasks/'+r['task']+'/'+r['view']+'/result.json">Indici, sottopicchi, statistiche e limiti</a></p>']
    md += ['', '## Errori',json.dumps(failures,indent=2)]
    (out/'REPORT.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    (figs/'APRI_QUI.html').write_text('\n'.join(links)+'</body>',encoding='utf-8')
    write(out/'RESULTS.json',rows);write(out/'FAILURES.json',failures);write(out/'WINDOW_COUNTS.json',windows)
    expected=sum(2 if t['kind']=='simulation' else 1 for t in tasks)
    ok=not failures and len(rows)==expected
    write(out/'run_status.json',dict(state='complete' if ok else 'partial',expected_views=expected,received_views=len(rows),failed_tasks=len(failures)))
    return ok


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--out',required=True)
    p.add_argument('--base');p.add_argument('--source');p.add_argument('--options');p.add_argument('--mk1')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--deadline-minutes',type=float,default=330.)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.worker:worker(json.loads(Path(a.worker).read_text()),out);return 0
    global STOP
    def stop(*_):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    tasks=inputs.make_plan(Path(a.base),Path(a.source),Path(a.options),Path(a.mk1))
    write(out/'TASK_PLAN.json',tasks);write(out/'run_status.json',dict(state='running'))
    write(out/'PROTOCOL.json',dict(variants=pd.VARIANTS,subpeaks=pd.SUB,bin_s=pd.DT,
        main_distance_s=1.,gaussian_length=100,gaussian_alpha=2.5,gaussian_sigma_s=.0198,
        anchor_pad_s=.05,comparison='independent paper-inspired controls; no adaptive local detection gate'))
    rows=[];failures=[];deadline=time.monotonic()+a.deadline_minutes*60
    def one(item):
        if STOP or time.monotonic()>=deadline:return item,None,'not_started_deadline_or_signal'
        dest=out/'tasks'/item['id'];dest.mkdir(parents=True,exist_ok=True);write(dest/'input.json',item)
        with (dest/'worker.log').open('w',encoding='utf-8') as log:
            try:rc=subprocess.run([sys.executable,'-B',str(HERE/'paper_run.py'),'--worker',str(dest/'input.json'),'--out',str(dest)],stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(2400,deadline-time.monotonic()))).returncode
            except subprocess.TimeoutExpired:return item,None,'timeout'
        if rc:return item,None,'worker_exit_'+str(rc)
        return item,json.loads((dest/'result.json').read_text()),None
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in cf.as_completed([pool.submit(one,t) for t in tasks]):
            item,rr,error=f.result()
            if error:failures.append(dict(task=item['id'],reason=error))
            else:rows.extend(rr)
            write(out/'progress.json',dict(done_views=len(rows),failed_tasks=len(failures)))
    return 0 if finalize(out,rows,failures,tasks) else 3


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:traceback.print_exc();raise
