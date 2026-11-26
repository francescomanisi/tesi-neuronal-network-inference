"""Internal numerical controls and diagnostic figures from existing AutoMIND raw files."""
import argparse
import concurrent.futures as cf
import copy
import hashlib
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
from core import FEATURES, write, digest
import coherence as co
import procedura as pr

SELF_ATOL = 1e-9
CACHE_ATOL = 1e-8
QUOTAS = [('recovered',10), ('long_added_already_measured',4), ('anchor_rejections',4),
          ('still_unmeasurable',4), ('unchanged_control',2)]
STOP = False


def category(row, name):
    a,b=row['v41'],row['v42']
    return dict(recovered=a['state']!='measured' and b['state']=='measured',
        long_added_already_measured=a['state']=='measured' and b['long_added']>0,
        anchor_rejections=b['anchor_rejections']>0,
        still_unmeasurable=b['state']!='measured',
        unchanged_control=b['long_added']==0 and a['state']=='measured')[name]


def select_examples(records):
    """Declared stratification, balanced across views; no visual hand selection."""
    rows=[r for r in records if r['state']=='analyzed'];chosen=[];used=set();strata=[]
    for name, quota in QUOTAS:
        buckets={v:sorted([r for r in rows if r['view']==v and category(r,name) and
                   (r['task'],r['view']) not in used],
                   key=lambda r:hashlib.sha256((name+'/'+r['task']+'/'+r['view']).encode()).hexdigest())
                   for v in ('native','mea60')}
        available=sum(map(len,buckets.values()));n=0
        while n<quota and any(buckets.values()):
            for view in ('native','mea60'):
                if buckets[view] and n<quota:
                    r=buckets[view].pop(0);key=(r['task'],r['view']);used.add(key)
                    chosen.append(dict(task=key[0],view=key[1],stratum=name));n+=1
        strata.append(dict(stratum=name,requested=quota,available_after_previous_strata=available,selected=n))
    return chosen,strata


def array_check(a,b,tol):
    x,y=np.asarray(a,float),np.asarray(b,float)
    if x.shape!=y.shape:return dict(passed=False,reason='shape_mismatch',left_shape=list(x.shape),right_shape=list(y.shape))
    if not np.isfinite(x).all() or not np.isfinite(y).all():return dict(passed=False,reason='nonfinite_values')
    error=float(np.max(np.abs(x-y))) if x.size else 0.
    return dict(passed=error<=tol,max_abs_diff=error)


def compare_frames(a,b,tol=CACHE_ATOL):
    checks={'state':a['state']==b['state'],'n_peaks':a['n_peaks']==b['n_peaks']}
    peaks=array_check(a['peaks_s'],b['peaks_s'],tol);checks['peaks']=peaks['passed']
    differences={}
    for key in FEATURES:
        x,y=a['features'][key],b['features'][key]
        if x is None or y is None:
            ok=x is None and y is None;differences[key]=dict(passed=ok,state='both_unavailable' if ok else 'availability_mismatch')
        else:differences[key]=array_check(x,y,tol)
        checks[key]=differences[key]['passed']
    return dict(passed=all(checks.values()),checks=checks,peaks=peaks,features=differences)


def numerical_control(burst, rebuilt, official_frame, rebuilt_frame):
    arrays={key:array_check(burst[key],rebuilt[key],SELF_ATOL) for key in
        ('burst_times','burst_heights','burst_widths','burst_width_heights','burst_width_ips','burst_kernels')}
    frames=compare_frames(official_frame,rebuilt_frame,SELF_ATOL)
    return dict(passed=all(r['passed'] for r in arrays.values()) and frames['passed'],
        state='compared' if official_frame['state']=='measured' else 'arrays_checked_features_unavailable',
        absolute_tolerance=SELF_ATOL,arrays=arrays,frames=frames)


def overlap_pairs(events):
    return [[i,j] for i,a in enumerate(events) for j,b in enumerate(events[i+1:],i+1)
        if a['start_s']<b['end_s'] and a['end_s']>b['start_s']]


def diagnostics(events, why, burst):
    widths=burst['burst_width_ips'];peaks=burst['burst_times'];cross=[]
    for i,ends in enumerate(widths):
        others=[j for j,t in enumerate(peaks) if j!=i and ends[0]<t<ends[1]]
        if others:cross.append(dict(peak_index=i,other_peak_indices=others))
    return dict(anchor_rejections=why,duplicate_anchor_rejections=sum(r['reason']=='duplicate_anchor' for r in why),
        overlapping_detection_supports=overlap_pairs(events),
        width95_contains_other_peaks=cross,
        interpretation='Diagnostics flag review cases; overlapping widths do not prove biological merging.')


def save_figures(dest, task, view, rate, fs, counts, detected, cached, computed, why, stratum):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=np.arange(len(rate))/fs;duration=counts.shape[1]*.1
    long=[e for e in detected['events'] if e['scale']=='lunga']
    centers=[e['peak_s'] for e in long[:2]]
    if not centers:
        centers=[r.get('anchor_s') for r in why if r.get('anchor_s') is not None][:1]
    if not centers:centers=[float(t[int(np.argmax(rate))])]
    ranges=[('intera',0.,duration)]+[('zoom%d'%(i+1),max(0.,p-15),min(duration,p+15)) for i,p in enumerate(centers)]
    files=[]
    for label,lo,hi in ranges:
        fig,axes=plt.subplots(3,1,figsize=(13,8),sharex=True,gridspec_kw={'height_ratios':[1,1.2,1]})
        m=(t>=lo)&(t<hi);axes[0].plot(t[m],rate[m],lw=.6,color='#303a44')
        for name,color,style in [('official','#777777','--'),('v41','#2468a2',':'),('v42','#b73535','-')]:
            for p in computed[name]['peaks_s']:
                if lo<=p<hi:axes[0].axvline(p,color=color,ls=style,alpha=.7,lw=.8)
        for e in long:
            if e['start_s']<hi and e['end_s']>lo:
                for ax in axes:ax.axvspan(max(lo,e['start_s']),min(hi,e['end_s']),color='#d75757',alpha=.13)
        axes[0].set_ylabel('Rate ufficiale\n(spike/s per unita)')
        i=max(0,int(lo/.1));j=min(counts.shape[1],int(np.ceil(hi/.1)))
        axes[1].imshow(counts[:,i:j]>0,aspect='auto',origin='lower',cmap='Greys',interpolation='nearest',extent=(i*.1,j*.1,0,counts.shape[0]))
        axes[1].set_ylabel('Canali/unita\nattivi per bin di 100 ms')
        tt=detected['t'];mm=(tt>=lo)&(tt<hi)
        axes[2].step(tt[mm],detected['occ'][mm],where='mid',color='#a3a8ae',lw=.7,label='Occupazione')
        axes[2].plot(tt[mm],detected['z'][mm],color='#2468a2',lw=1,label='Inviluppo breve')
        axes[2].plot(tt[mm],detected['z_long'][mm],color='#b73535',lw=1,label='Inviluppo lungo')
        axes[2].legend(loc='upper right',fontsize=8);axes[2].set_ylabel('Canali / eccesso\nrispetto al fondo');axes[2].set_xlabel('Tempo (s)')
        axes[2].set_xlim(lo,hi)
        fig.suptitle('%s / %s / %s | %s\nv4.1=%d, v4.2=%d; aggiunti lunghi=%d; rifiuti ancoraggio=%d'%
            (task,view,stratum,label,cached['v41']['n_events'],cached['v42']['n_events'],len(long),len(why)),fontsize=11)
        fig.text(.01,.005,'Picchi: grigio tratteggiato = AutoMIND; blu puntinato = v4.1; rosso = v4.2. Fasce rosse = supporti lunghi. Nessun clipping del rate.',fontsize=8)
        fig.tight_layout(rect=(0,.025,1,.94));filename=label+'.png';fig.savefig(dest/filename,dpi=130);plt.close(fig);files.append(filename)
    return files


def worker(item, options_path, dest):
    from fatt_run import official,parse_raw,source_rates,frame
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    spikes,excluded=parse_raw(item['source'])
    if excluded:raise ValueError('Raw precedentemente analizzato ora escluso: '+excluded)
    options=pickle.loads(Path(options_path).read_bytes());ss=official()
    mea,info=pr.mea_view(spikes,item['seed']);om=copy.deepcopy(options);om['params_analysis']['pop_sampler']={'exc':None}
    result=[]
    for view,data,opts in [('native',spikes,copy.deepcopy(options)),('mea60',mea,om)]:
        cached=item['cached'][view]
        t,rate,burst,kwargs=source_rates(data,opts,ss);fs=1/float(t[1]-t[0]);noise=co.analysis_noise(len(rate))
        off=frame(burst,ss)
        rebuilt=co.burst_from_indices(rate,fs,np.round(burst['burst_times']*fs).astype(int),kwargs,ss,noise)
        control=numerical_control(burst,rebuilt,off,frame(rebuilt,ss))
        r=dict(task=item['task'],view=view,source=item['source'],origin=cached['origin'],seed=item['seed'],
            state='checked',internal_control=control,official_cache=compare_frames(cached['official'],off),
            negative_rate_samples=int((rate<0).sum()),official=off,observation=info if view=='mea60' else {'channels':cached['channels']})
        if view in item['examples']:
            import detector_v2,detector_v42
            pops=opts['params_analysis']['pop_sampler']
            trains=[tr for pop,units in data.items() if pop!='t_end' and pop.split('_')[0] in pops for tr in units.values()]
            counts=detector_v2.bin_counts(trains,data['t_end'],.1)
            det=detector_v42.detect_counts(counts,data['t_end']);computed={'official':off};details={}
            for method in ('v41','v42'):
                events=[e for e in det['events'] if method=='v42' or e['scale']=='breve']
                indices,why=pr.anchor_indices_v2(events,rate,fs,kwargs['burst_wlen'],noise)
                b=co.burst_from_indices(rate,fs,indices,kwargs,ss,noise);fr=frame(b,ss);computed[method]=fr
                details[method]=dict(events=events,anchored=fr,cache=compare_frames(cached[method],fr),
                    event_count_matches=len(events)==cached[method]['n_events'],diagnostics=diagnostics(events,why,b))
            exdir=dest/view;exdir.mkdir(exist_ok=True)
            files=save_figures(exdir,item['task'],view,rate,fs,counts,det,cached,computed,
                details['v42']['diagnostics']['anchor_rejections'],item['examples'][view])
            r['example']=dict(stratum=item['examples'][view],detectors=details,figures=files)
            write(exdir/'events_and_diagnostics.json',r['example'])
        result.append(r)
    write(dest/'result.json',result)


def make_plan(source):
    from recupera import load_checked
    records,failures,_,selection=load_checked(source)
    if failures:raise ValueError('Il run sorgente ha worker falliti; chiarire la selezione prima di continuare')
    chosen,strata=select_examples(records);examples={}
    for e in chosen:examples.setdefault(e['task'],{})[e['view']]=e['stratum']
    bytask={}
    for r in records:
        if r['state']=='analyzed':bytask.setdefault(r['task'],{})[r['view']]=r
    items=[]
    for task,raw,origin in selection['items']:
        if task not in bytask:continue
        if set(bytask[task])!={'native','mea60'}:raise ValueError('Viste incomplete '+task)
        # Original run.py used 20261015+i for both S and B task cohorts.
        seed=20261015+int(task[1:])
        items.append(dict(task=task,source=raw,seed=seed,cached=bytask[task],examples=examples.get(task,{})))
    return items,chosen,strata


def summarize(out,items,records,failures,chosen,strata):
    expected=len(items)*2
    expected_keys={(item['task'],view) for item in items for view in ('native','mea60')}
    received_keys=[(r['task'],r['view']) for r in records]
    counts=dict(expected_records=expected,checked=len(records),task_failures=len(failures),
        identities_complete=set(received_keys)==expected_keys and len(received_keys)==len(set(received_keys)),
        internal_passed=sum(r['internal_control']['passed'] for r in records),
        internal_failed=sum(not r['internal_control']['passed'] for r in records),
        official_cache_mismatches=sum(not r['official_cache']['passed'] for r in records),
        expected_examples=len(chosen),completed_examples=sum('example' in r for r in records),
        detector_cache_mismatches=sum(not d['cache']['passed'] or not d['event_count_matches']
            for r in records if 'example' in r for d in r['example']['detectors'].values()),
        negative_rate_records=sum(r['negative_rate_samples']>0 for r in records))
    ok=(counts['checked']==expected and counts['identities_complete'] and not failures and counts['internal_failed']==0 and
        counts['official_cache_mismatches']==0 and counts['completed_examples']==len(chosen) and counts['detector_cache_mismatches']==0)
    write(out/'CHECK_SUMMARY.json',counts);write(out/'CHECK_RESULTS.json',records);write(out/'FAILURES.json',failures)
    write(out/'run_status.json',dict(state='complete' if ok else 'partial_or_failed',
        numerical_checks='passed' if ok else 'see_CHECK_SUMMARY',biological_validation='requires_visual_review'))
    lines=['# Controllo v4.2 sui raw salvati','',
        'Nessuna nuova simulazione o training. Rilevatori, soglie e semi congelati.',
        'Questi controlli verificano formule e riproducibilita; non validano biologicamente tutti i burst.','',
        '| Controllo | Risultato |','|---|---:|']
    lines += ['| %s | %s |'%(k,v) for k,v in counts.items()]
    lines += ['', 'Tolleranze assolute: formule interne 1e-9, confronto con archivio 1e-8.',
        'Le feature non disponibili sono confrontate come tali; gli array di picchi e larghezze vengono comunque verificati.',
        'Aprire FIGURE/APRI_QUI.html: campione stratificato di sviluppo, scelto prima del ricalcolo, non una verifica cieca.',
        'Ogni rifiuto di ancoraggio duplicato e ogni sovrapposizione e una segnalazione da esaminare, non una prova di errore biologico.',
        'In caso di cache mismatch non reinterpretare automaticamente i risultati precedenti: esaminare runtime, semi e opzioni.',
        'I rate negativi sono contati e mostrati senza clipping. Nessuna soglia e modificata in risposta alle figure.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    gallery=out/'FIGURE';gallery.mkdir(exist_ok=True)
    body=['<!doctype html><meta charset="utf-8"><title>Controllo v4.2</title>',
        '<style>body{font:17px system-ui;max-width:1300px;margin:35px auto;padding:15px}img{width:100%;border:1px solid #ddd}section{margin:50px 0}pre{white-space:pre-wrap}a{color:#2468a2}</style>',
        '<h1>v4.2: figure diagnostiche dalle simulazioni salvate</h1>',
        '<p>Campione di sviluppo stratificato. Blu: v4.1; rosso: v4.2; grigio: AutoMIND; fasce rosse: eventi lunghi aggiunti. Il raster e discretizzato a 100 ms.</p>',
        '<p>Valutare: aumento multicanale, ritorno al fondo, eventuali sottopicchi e duplicazioni. Le segnalazioni automatiche non sono un giudizio biologico.</p>',
        '<pre>'+html.escape(json.dumps(counts,indent=2))+'</pre>']
    for r in records:
        if 'example' not in r:continue
        ex=r['example'];body.append('<section><h2>%s / %s - %s</h2>'%(r['task'],r['view'],html.escape(ex['stratum'])))
        links='../tasks/'+r['task']+'/'+r['view']+'/'
        alerts={m:d['diagnostics'] for m,d in ex['detectors'].items()}
        body.append('<details><summary>Diagnostica numerica</summary><pre>'+html.escape(json.dumps(alerts,indent=2))+'</pre></details>')
        for filename in ex['figures']:body.append('<p>'+html.escape(filename)+'</p><img loading="lazy" src="'+links+filename+'">')
        body.append('</section>')
    if counts['completed_examples']!=len(chosen):body.append('<h2>ATTENZIONE: esempi mancanti. Consultare FAILURES.json e worker.log.</h2>')
    (gallery/'APRI_QUI.html').write_text('\n'.join(body),encoding='utf-8')
    return 0 if ok else 3


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',action='store_true')
    p.add_argument('--item');p.add_argument('--options',required=True);p.add_argument('--out',required=True)
    p.add_argument('--source');p.add_argument('--workers',type=int,default=int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    p.add_argument('--deadline-minutes',type=float,default=330);a=p.parse_args()
    if a.worker:
        worker(json.loads(Path(a.item).read_text()),a.options,a.out);return 0
    out=Path(a.out).resolve();source=Path(a.source).resolve()
    if out==source or source in out.parents or out in source.parents:raise ValueError('Sorgente/output devono essere disgiunti')
    if (out/'run_status.json').exists():raise FileExistsError('Output gia avviato')
    out.mkdir(parents=True,exist_ok=True);write(out/'run_status.json',dict(state='preflight'))
    items,chosen,strata=make_plan(source)
    missing=[r['source'] for r in items if not Path(r['source']).is_file()]
    if missing:write(out/'MISSING_INPUTS.json',missing);raise FileNotFoundError('Raw mancanti: %d; vedere MISSING_INPUTS.json'%len(missing))
    write(out/'EXAMPLE_SELECTION.json',dict(examples=chosen,strata=strata,quotas=QUOTAS))
    write(out/'TASK_PLAN.json',[{k:v for k,v in r.items() if k!='cached'} for r in items])
    write(out/'PROVENANCE.json',dict(source=str(source),options=str(Path(a.options).resolve()),options_sha256=digest(a.options),
        source_hashes={n:digest(source/n) for n in ['S_results.json','S_selection.json']},self_atol=SELF_ATOL,cache_atol=CACHE_ATOL,
        seed_rule='20261015 + task numeric index, matching original job 145463',examples='deterministic strata, not blinded'))
    write(out/'run_status.json',dict(state='running',tasks=len(items),examples=len(chosen)))
    deadline=time.monotonic()+a.deadline_minutes*60
    def stop(signum,frame):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop)
    if hasattr(signal,'SIGUSR1'):signal.signal(signal.SIGUSR1,stop)
    def one(item):
        dest=out/'tasks'/item['task'];dest.mkdir(parents=True,exist_ok=True);write(dest/'item.json',item)
        if STOP or time.monotonic()>deadline:return None,dict(task=item['task'],reason='deadline_or_stop')
        cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--worker','--item',str(dest/'item.json'),'--options',a.options,'--out',str(dest)]
        start=time.monotonic()
        with (dest/'worker.log').open('w',encoding='utf8') as log:
            try:rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=min(1200,max(1,deadline-time.monotonic()))).returncode
            except subprocess.TimeoutExpired:return None,dict(task=item['task'],reason='timeout')
        if rc:return None,dict(task=item['task'],reason='worker_exit_%d'%rc)
        try:result=json.loads((dest/'result.json').read_text())
        except Exception:return None,dict(task=item['task'],reason='missing_or_invalid_result')
        for r in result:r['task_wall_seconds']=time.monotonic()-start
        return result,None
    records=[];failures=[]
    with cf.ThreadPoolExecutor(max_workers=max(1,a.workers)) as pool:
        for result,error in pool.map(one,items):
            if error:failures.append(error)
            else:records.extend(result)
            write(out/'progress.json',dict(checked_records=len(records),failed_tasks=len(failures),total_tasks=len(items)))
    return summarize(out,items,records,failures,chosen,strata)


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:
        traceback.print_exc();raise SystemExit(2)
