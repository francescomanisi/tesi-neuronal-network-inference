"""HPC development comparison; no simulation, training, inference or raw mutation."""
import argparse
import concurrent.futures as cf
import copy
import html
import json
import os
import pickle
import signal
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from core import write, digest
import coherence as co
import procedura as pr
from fatt_run import official, source_rates, frame, parse_raw
from audit import numerical_control, compare_frames
import hybrid

HERE = Path(__file__).resolve().parent
METHODS = ['official80', 'v42', 'hybrid_drop80', 'hybrid_drop60', 'hybrid_drop90']
STOP = False


def simulate_views(item, options):
    data, excluded = parse_raw(item['source'])
    if excluded: raise ValueError('Previously analyzed input now excluded: '+excluded)
    mea, observation = pr.mea_view(data, item['seed'])
    for view, spikes in [('native', data), ('mea60', mea)]:
        opts = copy.deepcopy(options)
        if view == 'mea60': opts['params_analysis']['pop_sampler'] = {'exc': None}
        pops = opts['params_analysis']['pop_sampler']
        trains = [tr for pop, units in spikes.items() if pop != 't_end' and pop.split('_')[0] in pops
                  for tr in units.values()]
        ss = official(); t, rate, burst, kwargs = source_rates(spikes, opts, ss)
        yield view, trains, spikes['t_end'], t, rate, burst, kwargs, ss, co.ANALYSIS_SEED, dict(
            convention='previous simulation source_rates: dt_bin=dt_poprate, author smoothing',
            raw_sha256=digest(item['source']), options_sha256=digest(item['options']),
            observation=observation if view == 'mea60' else {'channels': len(trains)})


def real_view(item):
    import backend
    b = backend.Backend(item['options'])
    if item['kind'] == 'null':
        rng = np.random.default_rng(item['seed']); d = 120.; trains=[]
        for i in range(60):
            hz = 3. if item['null_type'] == 'tonic' else .1
            ts = np.sort(rng.uniform(0,d,rng.poisson(hz*d)))
            if item['null_type'] == 'single_channel' and i == 0:
                extra = np.concatenate([rng.uniform(t,t+.5,100) for t in np.arange(5,115,5)])
                ts = np.sort(np.r_[ts, extra])
            trains.append(ts)
        fs=25000.; provenance=dict(null_type=item['null_type'], seed=item['seed'],
            assumption='independent homogeneous Poisson channels; optional one bursting channel')
    else:
        import spiq_io
        meta = spiq_io.read_meta(item['source']); trains, info = spiq_io.read_spikes(item['source'],meta)
        d, fs = meta['duration_s'], meta['fs']
        provenance=dict(metadata=meta, spike_import=info, metadata_sha256=digest(Path(item['source'])/'meta.toml'))
    t, rate, events = b.analyze(trains,fs,d)
    np.random.seed(backend.SEED)
    burst=b.ss.get_popburst_peaks(rate,fs=1/b.dt,**b.kwargs)
    if not np.array_equal(burst['burst_times'], [e['peak_s'] for e in events]):
        raise ValueError('Backend official peak reconstruction mismatch')
    provenance.update(backend=b.provenance, convention='frozen real-MEA MK1 backend, shared rate for all methods')
    yield 'real' if item['kind'] != 'null' else 'null',trains,d,t,rate,burst,b.kwargs,b.ss,backend.SEED,provenance


def demo_view(item):
    from demo_prepare import prepare
    p=json.loads(Path(item['source']).read_text())
    for key in ('spikes','options'):
        if digest(p[key+'_path']) != p[key+'_sha256']: raise ValueError('Demo reference changed: '+key)
    with Path(p['spikes_path']).open('rb') as f: spikes=pickle.load(f)
    data,trains,info=prepare(spikes,250.)
    with Path(p['options_path']).open('rb') as f: opts=pickle.load(f)
    ss=official(); t,rate,burst,kwargs=source_rates(data,opts,ss)
    yield 'reference',trains,data['t_end'],t,rate,burst,kwargs,ss,co.ANALYSIS_SEED,dict(
        source=p, crop=info, convention='frozen previous Demo2 reference convention')


def plot(dest, label, rate, fs, counts, hyb, frames, windows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    duration=len(rate)/fs; dt=hybrid.CONFIG['bin_s']
    ranges=[('intera',0.,duration)]
    if windows: ranges += [(w['window_id'],w['start_s'],w['end_s']) for w in windows]
    else:
        ranges += [('inizio',0.,min(30.,duration))]
        a=frames['hybrid_drop80']['peaks_s']; old=frames['v42']['peaks_s']
        added=[p for p in a if not any(abs(p-q)<.5 for q in old)]
        p=added[0] if added else float(np.argmax(rate)/fs)
        ranges += [('dettaglio',max(0.,p-10.),min(duration,p+20.))]
    files=[]; t=np.arange(len(rate))/fs; tt=(np.arange(len(hyb['envelope']))+.5)*dt
    colors={'official80':'#888888','v42':'#2475b7','hybrid_drop80':'#bd2533'}
    for name,lo,hi in ranges:
        if hi<=lo or lo>=duration: continue
        hi=min(hi,duration)
        fig,ax=plt.subplots(4,1,figsize=(13,9),sharex=True,gridspec_kw={'height_ratios':[1,1,1.3,.7]})
        mask=(t>=lo)&(t<hi); ax[0].plot(t[mask],rate[mask],c='#30343a',lw=.55)
        ax[0].set_ylabel('Rate ufficiale')
        m=(tt>=lo)&(tt<hi);ax[1].plot(tt[m],hyb['envelope'][m],c='black',lw=.9,label='Rate medio 100 ms + sigma 50 ms')
        ax[1].plot(tt[m],hyb['baseline'][m],c='#a37824',label='Fondo locale P20 / 60 s')
        for dec in hyb['decisions']['hybrid_drop80']:
            if dec['right_s']>=lo and dec['left_s']<hi:
                ax[1].plot([max(lo,dec['left_s']),min(hi,dec['right_s'])],[dec['threshold']]*2,
                    c='green' if dec['separated'] else 'orange',lw=1.4)
        ax[1].legend(fontsize=7,loc='upper right');ax[1].set_ylabel('Inviluppo /\nsoglia di riarmo')
        i=max(0,int(lo/dt));j=min(counts.shape[1],int(np.ceil(hi/dt)))
        ax[2].imshow(counts[:,i:j]>0,origin='lower',aspect='auto',interpolation='nearest',cmap='Greys',extent=(i*dt,j*dt,0,len(counts)))
        ax[2].set_ylabel('Canali/unita attivi\nper bin di 100 ms')
        for row,(method,color) in enumerate(colors.items()):
            p=[q for q in frames[method]['peaks_s'] if lo<=q<hi]
            ax[3].scatter(p,[row]*len(p),c=color,s=18)
        ax[3].set_yticks([0,1,2],['AutoMIND 80%','v4.2','Ibrido calo 80%'],fontsize=8)
        ax[3].set_ylim(-.5,2.5);ax[3].set_xlabel('Tempo (s)');ax[3].set_xlim(lo,hi)
        fig.suptitle(label+' | '+name+'\n'+', '.join(k+': '+str(frames[k]['n_peaks']) for k in colors)+' (intera traccia)',fontsize=10)
        fig.text(.01,.006,'Verde: calo sostenuto sufficiente; arancio: picchi uniti. Marker = picchi, non prova di correttezza biologica.',fontsize=8)
        fig.tight_layout(rect=(0,.025,1,.94));fn=name+'.png';fig.savefig(dest/fn,dpi=110);plt.close(fig);files.append(fn)
    return files


def analyze(item,dest):
    import detector_v2, detector_v42
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    if item['kind']=='simulation':
        with Path(item['options']).open('rb') as f: options=pickle.load(f)
        views=simulate_views(item,options)
    elif item['kind']=='demo': views=demo_view(item)
    else: views=real_view(item)
    results=[]
    for view,trains,duration,t,rate,burst,kwargs,ss,seed,provenance in views:
        if not np.isclose(kwargs['min_burst_height_ratio'],.8):
            raise ValueError('Expected original official ratio .8; do not change silently')
        out=dest/view;out.mkdir(exist_ok=True)
        fs=1/float(t[1]-t[0]);noise=co.analysis_noise(len(rate),seed)
        signed=item['kind'] in ('utsa','i23252','null')
        rate_audit=hybrid.rate_diagnostics(rate,fs,allow_signed_rate=signed)
        write(out/'rate_diagnostics.json',rate_audit)
        official_indices=np.round(np.asarray(burst['burst_times'])*fs).astype(int)
        rebuilt=co.burst_from_indices(rate,fs,official_indices,kwargs,ss,noise)
        control=numerical_control(burst,rebuilt,frame(burst,ss),frame(rebuilt,ss))
        if not control['passed']: raise ValueError('Official numerical self-control failed')
        counts=detector_v2.bin_counts(trains,duration,.1)
        det=detector_v42.detect_counts(counts,duration)
        v42_indices,why=pr.anchor_indices_v2(det['events'],rate,fs,kwargs['burst_wlen'],noise)
        h=hybrid.detect(v42_indices,official_indices,rate,fs,counts,kwargs['burst_wlen'],noise,allow_signed_rate=signed)
        frames={'official80':frame(burst,ss), 'v42':frame(co.burst_from_indices(rate,fs,v42_indices,kwargs,ss,noise),ss)}
        widths={}; event_lists={}
        for method,ev in h['variants'].items():
            b=co.burst_from_indices(rate,fs,[e['index'] for e in ev],kwargs,ss,noise)
            frames[method]=frame(b,ss);widths[method]=b['burst_width_ips'];event_lists[method]=ev
        cached_check=None
        if item['kind']=='simulation':
            cached=item['cached'][view]
            cached_check=dict(official=compare_frames(cached['official'],frames['official80']),
                              v42=compare_frames(cached['v42'],frames['v42']))
            if not all(x['passed'] for x in cached_check.values()):
                raise ValueError('Frozen method no longer reproduces source cache')
        windows=item.get('windows',[])
        files=plot(out,item['id']+'/'+view,rate,fs,counts,h,frames,windows)
        wrows=[]
        for w in windows:
            wrows.append(dict(window=w, peak_counts={k:sum(w['start_s']<=p<w['end_s'] for p in f['peaks_s']) for k,f in frames.items()}))
        row=dict(task=item['id'],kind=item['kind'],view=view,source=item.get('source'),duration_s=duration,
                 provenance=provenance,rate_diagnostics=rate_audit,execution='computed_fix',internal_control=control,cache_control=cached_check,
                 frames=frames,raw_v42_event_count=len(det['events']),v42_summary=det['summary'],
                 v42_anchor_rejections=why,hybrid_proposals=h['proposals'],hybrid_rejections=h['rejected'],
                 hybrid_events=event_lists,hybrid_decisions=h['decisions'],official_width95=widths,
                 windows=wrows,figures=files,
                 caution='Two active channels do not establish synchrony above tonic background; no inherited false-rate bound.')
        write(out/'result.json',row);results.append(row)
    write(dest/'result.json',results)


def make_plan(base,source,options,mk1):
    records=json.loads((source/'S_results.json').read_text()); selection=json.loads((source/'S_selection.json').read_text())
    examples=json.loads((HERE/'EXAMPLE_SELECTION.json').read_text())['examples']
    selected={e['task'] for e in examples};selected.update(['B293','S115','S239','B033'])
    cache={}
    for r in records:
        if r['state']=='analyzed': cache.setdefault(r['task'],{})[r['view']]=r
    tasks=[]
    for task,raw,origin in selection['items']:
        if task in selected:
            if set(cache.get(task,{}))!={'native','mea60'}: raise ValueError('Incomplete cached views: '+task)
            tasks.append(dict(id=task,kind='simulation',source=raw,seed=20261015+int(task[1:]),options=str(options),cached=cache[task]))
    if {t['id'] for t in tasks}!=selected: raise ValueError('Missing selected simulations')
    uw=json.loads((HERE/'U_REVIEW.json').read_text())['windows']
    for n,r in enumerate(json.loads((HERE/'UTSA_INPUTS.json').read_text())):
        tasks.append(dict(id='UTSA%02d'%n,kind='utsa',source=r['path'],options=str(mk1),
                          windows=[w for w in uw if w['recording']==r['id']]))
    nw=json.loads((HERE/'FINESTRE_N.json').read_text())['windows']
    rats=sorted((base/'nuovi_dati_i23252').glob('*.dat'))
    if len(rats)!=6: raise ValueError('Expected six i23252 recordings')
    for n,f in enumerate(rats):
        tasks.append(dict(id='I23252_%02d'%n,kind='i23252',source=str(f),options=str(mk1),
                          windows=[w for w in nw if Path(w['path']).name==f.name]))
    demos=sorted({f.parent/'provenance.json' for f in (base/'v4_riferimento_demo2').glob('*/slurm_145110.out')})
    if len(demos)!=1: raise ValueError('Demo2 original provenance ambiguous/missing: '+str(demos))
    tasks.append(dict(id='DEMO2',kind='demo',source=str(demos[0])))
    for n,typ in enumerate(['tonic','single_channel']):
        tasks.append(dict(id='NULL_'+typ,kind='null',null_type=typ,seed=20261015+n,options=str(mk1)))
    missing=[t['source'] for t in tasks if 'source' in t and not Path(t['source']).exists()]
    if missing: raise FileNotFoundError('Missing inputs: '+repr(missing))
    return tasks


def report(out,records,failures,expected):
    figdir=out/'FIGURE';figdir.mkdir(exist_ok=True)
    links=[];lines=['# Ibrido v4.2 / AutoMIND: prova di sviluppo','',
        'Calo relativo 80% = ipotesi nuova. AutoMIND 80% del massimo = altro criterio.',
        'Statistiche calcolabili e accordo fra conteggi NON sono accuratezza biologica.',
        'Finestre note: regressione/sviluppo; annotazioni U/N non indipendenti, ambiguita conservate.',
        'Il ramo AutoMIND aggiunge proposte: il controllo minimo di due canali non elimina il fondo tonico.',
        'Nessun limite sui falsi positivi della v4.2 si trasferisce automaticamente all\'ibrido.', '',
        '| Caso | Vista | Ufficiale | v4.2 | Ibrido80 | Ibrido60 | Ibrido90 |','|---|---|---:|---:|---:|---:|---:|']
    all_windows=[]
    for r in records:
        lines.append('| '+r['task']+' | '+r['view']+' | '+' | '.join(str(r['frames'][k]['n_peaks']) for k in METHODS)+' |')
        all_windows.extend([dict(task=r['task'],**w) for w in r['windows']])
        p='../tasks/'+r['task']+'/'+r['view']+'/'
        title=html.escape(r['task']+'/'+r['view'])
        links.append('<h2>'+title+'</h2><p>'+html.escape(', '.join(k+'='+str(r['frames'][k]['n_peaks']) for k in METHODS))+'</p>')
        for fn in r['figures']:
            url=p+fn;links.append('<p><a href="'+html.escape(url,quote=True)+'">'+html.escape(fn)+'</a></p>')
            if fn!='intera.png': links.append('<img loading="lazy" style="width:100%;max-width:1200px" src="'+html.escape(url,quote=True)+'">')
        links.append('<a href="'+p+'result.json">Eventi, raggruppamenti e statistiche</a>')
    lines += ['', 'Viste riusate: '+str(sum(r.get('execution')=='reused_previous_success' for r in records)),
              'Nuova elaborazione: '+str(sum(r.get('execution')=='computed_fix' for r in records)),
              'Fix: rate filtrato con segno preservato sui reali/null; nessun clipping o cambio di soglie.',
              '', '## Fallimenti', '', json.dumps(failures,ensure_ascii=False,indent=2)]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'RESULTS.json',records);write(out/'WINDOW_COUNTS.json',all_windows);write(out/'FAILURES.json',failures)
    (figdir/'APRI_QUI.html').write_text('<!doctype html><meta charset="utf-8"><title>Ibrido v4.2 / AutoMIND</title>'
        '<body style="font:16px sans-serif;max-width:1250px;margin:30px auto"><h1>Prova ibrida: sviluppo</h1>'
        '<p>Grigio AutoMIND; blu v4.2; rosso ibrido. Calo 80% sopra fondo per almeno 200 ms. '
        'I conteggi non indicano chi ha ragione. Aprire le tracce intere e i dettagli prima di giudicare.</p>'+''.join(links)+'</body>',encoding='utf-8')
    expected_views=sum(2 if t['kind']=='simulation' else 1 for t in expected)
    ok=not failures and len(records)==expected_views
    write(out/'run_status.json',dict(state='complete' if ok else 'partial',expected_views=expected_views,received_views=len(records),failures=len(failures)))
    return ok


def resume_successes(source,out,tasks):
    """Reuse only signed-free successful views from the exact reviewed v1 run."""
    contract=json.loads((HERE/'RESUME_CONTRACT.json').read_text())
    if hybrid.CONFIG!=contract['config']:raise ValueError('Detection config changed: cannot reuse')
    source=Path(source)
    if source.resolve()==out.resolve():raise ValueError('Output must differ from resume input')
    if digest(source/'RESULTS.json')!=contract['results_sha256']:raise ValueError('Previous results changed')
    for name,expected in contract['code_sha256'].items():
        if digest(source/'code'/name)!=expected:raise ValueError('Previous code changed: '+name)
    rows=json.loads((source/'RESULTS.json').read_text());bytask={}
    for r in rows:
        if r['kind'] not in ('simulation','demo'):raise ValueError('Unexpected signed-domain cached result')
        if not r['internal_control']['passed']:raise ValueError('Failed cached self control')
        if r['kind']=='simulation' and not all(c['passed'] for c in r['cache_control'].values()):
            raise ValueError('Failed previous cache controls')
        bytask.setdefault(r['task'],[]).append(r)
    recovered=[];reused=set()
    for item in tasks:
        rr=bytask.get(item['id'])
        if rr is None:continue
        expected={'native','mea60'} if item['kind']=='simulation' else {'reference'}
        if len(rr)!=len(expected) or {r['view'] for r in rr}!=expected:raise ValueError('Incomplete reused task')
        for r in rr:
            if r['kind']!=item['kind'] or r['source']!=item['source']:raise ValueError('Reused input mismatch')
        oldtask=source/'tasks'/item['id'];newtask=out/'tasks'/item['id']
        previous=json.loads((oldtask/'input.json').read_text())
        if previous!=item:raise ValueError('Task contract changed: '+item['id'])
        if newtask.exists():raise ValueError('Do not overwrite output task: '+str(newtask))
        shutil.copytree(oldtask,newtask)
        for r in rr:
            r['execution']='reused_previous_success';r['reused_from']=str(source)
            write(newtask/r['view']/'result.json',r)
        write(newtask/'result.json',rr);recovered.extend(rr);reused.add(item['id'])
    if len(recovered)!=45:raise ValueError('Expected exactly 45 reviewed successful views')
    write(out/'REUSED.json',dict(source=str(source),views=len(recovered),tasks=sorted(reused),contract=contract))
    return recovered,reused


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--out',required=True)
    p.add_argument('--base');p.add_argument('--source');p.add_argument('--options');p.add_argument('--mk1')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--deadline-minutes',type=float,default=330.)
    p.add_argument('--resume-source')
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.worker:
        analyze(json.loads(Path(a.worker).read_text()),out);return 0
    global STOP
    def stop(*_):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    tasks=make_plan(Path(a.base),Path(a.source),Path(a.options),Path(a.mk1));write(out/'TASK_PLAN.json',tasks)
    write(out/'PROTOCOL.json',dict(hybrid=hybrid.CONFIG,selection='all tasks in previous 24-view audit examples, both views; plus named failures if absent',
        real='8 UTSA + 6 i23252, whole recordings; Demo2 first250s; two artificial null diagnostics',
        inference='none; no simulation or training', source_run=a.source,
        fix='Allow signed filtered rate only for real/null MK1 backend, preserving all samples',resume_source=a.resume_source))
    write(out/'run_status.json',dict(state='running'));deadline=time.monotonic()+a.deadline_minutes*60
    records=[];failures=[];reused=set()
    if a.resume_source:records,reused=resume_successes(a.resume_source,out,tasks)
    def one(item):
        if STOP or time.monotonic()>=deadline: return item,None,'not_started_deadline_or_signal'
        dest=out/'tasks'/item['id'];dest.mkdir(parents=True,exist_ok=True)
        write(dest/'input.json',item)
        timeout=max(1,min(2400,deadline-time.monotonic()))
        with (dest/'worker.log').open('w',encoding='utf-8') as log:
            try: rc=subprocess.run([sys.executable,'-B',str(HERE/'experiment.py'),'--worker',str(dest/'input.json'),'--out',str(dest)],stdout=log,stderr=subprocess.STDOUT,timeout=timeout).returncode
            except subprocess.TimeoutExpired: return item,None,'worker_timeout'
        if rc: return item,None,'worker_exit_'+str(rc)
        return item,json.loads((dest/'result.json').read_text()),None
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(one,t) for t in tasks if t['id'] not in reused]
        for f in cf.as_completed(futures):
            item,rows,error=f.result()
            if error: failures.append(dict(task=item['id'],reason=error))
            else: records.extend(rows)
            write(out/'progress.json',dict(done_views=len(records),failed_tasks=len(failures)))
    records.sort(key=lambda r:(r['kind'],r['task'],r['view']))
    return 0 if report(out,records,failures,tasks) else 3


if __name__=='__main__':
    try: raise SystemExit(main())
    except Exception:
        traceback.print_exc();raise
