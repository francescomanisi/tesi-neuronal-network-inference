import argparse
import ast
import copy
import csv
import json
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from core import FEATURES, write, digest, stats, select, classify
import detector_v4


def official():
    # Load frozen official numerical module, bypassing package circular imports.
    import importlib.util
    p = Path(__file__).parent/'spikes_summary_official.py'
    spec=importlib.util.spec_from_file_location('audit_official_spikes',p)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def source_rates(spikes, options, ss):
    import brian2 as b2
    p=options['params_analysis']; dt=float(p['dt_poprate']/b2.second)
    duration=float(spikes['t_end'])
    raw=ss.compute_poprate_from_spikes(spikes, t_collect=(0,duration),dt=dt,dt_bin=dt,
                                      pop_sampler={k.split('_')[0]:None for k in spikes if k!='t_end'})
    for pop in p['pop_sampler']:
        key=pop+'_rate'
        if key in raw: raw[key]=ss.smooth_with_gaussian(raw[key],dt,p['smooth_std'])
    rate=ss.compute_average_pop_rates(raw,p['pop_sampler'])
    kwargs={k:v for k,v in p.items() if 'burst_' in k}
    kwargs['verbose']=False
    np.random.seed(20261013)
    burst=ss.get_popburst_peaks(rate,fs=1/dt,**kwargs)
    return raw['t_ds'], rate, burst, kwargs


def frame_features(burst, ss):
    if len(burst['burst_kernels']) <= 1:
        return dict(features={k:None for k in FEATURES}, state='insufficient_complete_epochs')
    df=ss.compute_burst_summaries(burst)
    return dict(features={k:float(df.iloc[0][k]) for k in FEATURES}, state='measured')


def remap_v4(events, rate, dt, kwargs, ss):
    """Experimental bridge: v4 selection + official rate prominence/95% width.

    Snap to nearest local maximum within 0.3 s; do not silently discard failures.
    This is a new selection procedure, not the official detection pipeline.
    """
    from scipy import signal
    maxima=signal.find_peaks(rate)[0]
    mapped=[]; reasons=[]
    for i,e in enumerate(events):
        distance=np.abs(maxima*dt-e['peak_s'])
        nearby=maxima[distance <= .3]
        if not len(nearby):
            reasons.append(dict(index=i, reason='no_rate_maximum_within_0.3s')); continue
        k=int(nearby[np.argmin(np.abs(nearby*dt-e['peak_s']))])
        if k in mapped:
            reasons.append(dict(index=i,reason='duplicate_mapped_rate_peak')); continue
        mapped.append(k)
    mapped=np.array(sorted(mapped), dtype=int)
    if not len(mapped): return {k:None for k in FEATURES},reasons,[],[]
    prom=signal.peak_prominences(rate,mapped,wlen=int(kwargs['burst_wlen']/dt))
    widths, _, left, right=signal.peak_widths(rate,mapped,
        rel_height=kwargs['burst_rel_height'],prominence_data=prom)
    kernels=ss._collect_epochs(rate,mapped,[int(x/dt) for x in kwargs['burst_win']],False)
    b=dict(burst_times=mapped*dt,burst_heights=rate[mapped],burst_kernels=kernels,
           burst_widths=widths*dt,burst_width_ips=np.column_stack((left,right))*dt)
    return frame_features(b,ss)['features'],reasons,(mapped*dt).tolist(),(widths*dt).tolist()


def parse_raw(path):
    import brian2 as b2
    with Path(path).open('rb') as f: raw=pickle.load(f)
    if not isinstance(raw,(tuple,list)) or len(raw)!=3: raise ValueError('Unsupported raw simulator tuple')
    params,spikes,_=raw
    duration=float(params['params_settings']['sim_time']/b2.second)
    if params['params_analysis'].get('early_stopped',False): raise ValueError('Early stopped simulation')
    if not np.isclose(duration,200.1): raise ValueError('Expected complete 200.1 s simulation')
    if 't_end' in spikes and not np.isclose(float(spikes['t_end']),duration): raise ValueError('Duration mismatch')
    out={}
    for pop, units in spikes.items():
        if pop=='t_end': continue
        if not pop.endswith('_spikes') or not isinstance(units,dict): raise ValueError('Unsupported population')
        out[pop]={}
        for unit,train in units.items():
            a=np.asarray(train,float)
            if not np.isfinite(a).all() or (a<0).any() or (a>=duration).any(): raise ValueError('Invalid spike seconds')
            out[pop][unit]=np.sort(a)
    out['t_end']=duration
    return out


def worker(raw, options_path, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    spikes=parse_raw(raw)
    with Path(options_path).open('rb') as f: options=pickle.load(f)
    ss=official()
    records=[]
    views=[('native',spikes,copy.deepcopy(options))]
    if 'exc_spikes' not in spikes: raise ValueError('No excitatory spikes')
    units=list(sorted(spikes['exc_spikes'],key=str))
    rng=np.random.default_rng(20261013)
    take=rng.choice(len(units),min(60,len(units)),replace=False)
    sub={'exc_spikes':{i:spikes['exc_spikes'][units[j]] for i,j in enumerate(take)},'t_end':spikes['t_end']}
    subopts=copy.deepcopy(options);subopts['params_analysis']['pop_sampler']={'exc':None}
    views.append(('60_exc_neurons',sub,subopts))
    for view,data,opts in views:
        t,rate,burst,kwargs=source_rates(data,opts,ss)
        official_features=frame_features(burst,ss)
        pops=opts['params_analysis']['pop_sampler']
        # v4 uses channel activity. Native simulated units are diagnostic channels,
        # not an actual MEA observation; record population selection explicitly.
        trains=[train for pop,us in data.items() if pop!='t_end' and pop.split('_')[0] in pops
                for train in us.values()]
        v4=detector_v4.detect(trains,data['t_end'])
        events=v4['events']
        operational=stats([e['peak_s'] for e in events],
                          [e['end_s']-e['start_s'] for e in events],
                          [e['end_s']-e['peak_s'] for e in events])
        hybrid,reasons,mapped,widths=remap_v4(events,rate,float(t[1]-t[0]),kwargs,ss)
        record=dict(view=view, source=str(raw), duration_s=data['t_end'], channels=len(trains),
            native_pop_sampler=list(pops), official=official_features,
            official_peaks=burst['burst_times'],v4_events=events, v4_summary=v4['summary'],
            v4_operational_features=operational, hybrid_features=hybrid,
            hybrid_unmapped=reasons,hybrid_peaks=mapped,
            comparison_operational=classify(official_features['features'],operational),
            comparison_hybrid=classify(official_features['features'],hybrid),
            negative_rate_samples=int((rate<0).sum()),raw_sha256=digest(raw),
            options_sha256=digest(options_path),effective_burst_settings=kwargs)
        records.append(record)
        write(out/(view+'.json'),record)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,1,figsize=(13,6),sharex=True)
        axes[0].plot(t,rate,lw=.6,color='black',label='Rate ufficiale')
        for p in burst['burst_times']: axes[0].axvline(p,color='blue',alpha=.5,lw=.7)
        for e in events: axes[0].axvline(e['peak_s'],color='red',alpha=.5,lw=.7)
        axes[0].set_ylabel('Rate (Hz)');axes[0].set_title(view+' | blu: AutoMIND; rosso: v4')
        axes[1].plot(v4['t'],v4['occ'],lw=.7,label='Canali attivi / 100 ms')
        axes[1].plot(v4['t'],v4['z'],lw=.7,label='Inviluppo v4')
        axes[1].set_xlabel('Tempo (s)');axes[1].legend();fig.tight_layout()
        fig.savefig(out/(view+'.png'),dpi=150);fig.savefig(out/(view+'.svg'));plt.close(fig)
    write(out/'result.json',records)


def figures(run, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for view in ('native','60_exc_neurons'):
        fig,axes=plt.subplots(2,2,figsize=(10,8))
        for key,ax in zip(FEATURES,axes.flat):
            for mode,color in [('v4_operational_features','orange'),('hybrid_features','red')]:
                pairs=[(r['official']['features'][key],r[mode][key]) for r in records if r['view']==view
                       and r['official']['features'][key] is not None and r[mode][key] is not None]
                pairs=np.array(pairs,float)
                if len(pairs):
                    mask=np.isfinite(pairs).all(axis=1);pairs=pairs[mask]
                    if len(pairs):
                        ax.scatter(pairs[:,0],pairs[:,1],color=color,s=18,label=mode)
                        low=float(pairs.min());high=float(pairs.max());ax.plot([low,high],[low,high],'k--',lw=.7)
            ax.set_title(key);ax.set_xlabel('AutoMIND');ax.set_ylabel('Procedura v4');ax.legend(fontsize=6)
        fig.suptitle(view+' — stessa osservazione, stesso rate');fig.tight_layout()
        fig.savefig(run/('confronto_'+view+'.png'),dpi=150);fig.savefig(run/('confronto_'+view+'.svg'));plt.close(fig)


def audit(args):
    run=Path(args.out).resolve();run.mkdir(parents=True,exist_ok=True)
    sources=[]
    base=Path(args.base).resolve()
    for name in ('nsf_ricostruzione','round_mirato','verifica_multiseed','round_locale_0018','posterior_4plus3'):
        root=base/name
        if root.exists(): sources.extend(root.rglob('simulation_raw.pickle'))
    if not sources: raise ValueError('No simulation_raw.pickle under documented source roots')
    chosen=select(sources,args.limit)
    write(run/'selection.json',dict(available=len(sources),chosen=list(map(str,chosen)),limit=args.limit,
        rule='run-stratified path hash, no feature-based selection', options=args.options))
    write(run/'run_status.json',dict(state='running',planned=len(chosen)))
    records=[]; failures=[];started=time.monotonic()
    for i,path in enumerate(chosen):
        if time.monotonic()-started > 5*3600:
            failures.append(dict(source=str(path),reason='soft_deadline_unattempted'));continue
        dest=run/'tasks'/f'{i:03d}';dest.mkdir(parents=True,exist_ok=True)
        with (dest/'worker.log').open('w',encoding='utf-8') as log:
            try:
                rc=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',
                    '--raw',str(path),'--options',args.options,'--out',str(dest)],
                    stdout=log,stderr=subprocess.STDOUT,timeout=900).returncode
                if rc: failures.append(dict(source=str(path),reason='worker_failed',exit_code=rc))
                else: records.extend(json.loads((dest/'result.json').read_text()))
            except subprocess.TimeoutExpired: failures.append(dict(source=str(path),reason='worker_timeout_900s'))
        write(run/'results.json',records);write(run/'failures.json',failures)
    rows=[]
    for r in records:
        for mode in ('v4_operational_features','hybrid_features'):
            for key in FEATURES:
                comp=classify(r['official']['features'],r[mode])[key]
                rows.append(dict(source=r['source'],view=r['view'],method=mode,feature=key,
                                 official=r['official']['features'][key],v4=r[mode][key],**comp))
    if rows:
        with (run/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        figures(run,records)
    complete=len(records)==2*len(chosen) and not failures
    write(run/'run_status.json',dict(state='complete' if complete else 'partial',planned=len(chosen),
         successful_views=len(records),failed=len(failures),posterior_trained=False))
    summary=[]
    for view in ('native','60_exc_neurons'):
        for mode in ('v4_operational_features','hybrid_features'):
            for key in FEATURES:
                vals=[r['log10_ratio'] for r in rows if r['view']==view and r['method']==mode
                      and r['feature']==key and r['log10_ratio'] is not None]
                summary.append(dict(view=view, method=mode, feature=key, comparable=len(vals),
                    median_log10_ratio=float(np.median(vals)) if vals else None,
                    median_abs_log10_ratio=float(np.median(np.abs(vals))) if vals else None))
    write(run/'comparison_summary.json',summary)
    table='\n\n| Osservazione | Metodo | Feature | N comparabili | Mediana log10(v4/ufficiale) |\n|---|---|---|---:|---:|\n'
    for r in summary:
        value='NA' if r['median_log10_ratio'] is None else f"{r['median_log10_ratio']:.4f}"
        table+=f"| {r['view']} | {r['method']} | {r['feature']} | {r['comparable']} | {value} |\n"
    (run/'REPORT.md').write_text('# Compatibilita v4 / AutoMIND\n\n'
        f'Simulazioni pianificate: {len(chosen)}; osservazioni riuscite: {len(records)}; fallimenti: {len(failures)}.\n\n'
        'Native: popolazioni originali selezionate dalle opzioni Demo 2. 60_exc_neurons: sottocampione '
        'diagnostico di neuroni singoli; NON riproduce un MEA multiunita. I confronti dei rilevatori sono '
        'sempre entro la stessa osservazione.\n\n'
        'v4_operational_features cambia selezione e definizione di larghezza/offset. hybrid_features '
        'seleziona con v4, aggancia al massimo locale di rate entro 0.3 s e usa larghezza/offset '
        'ufficiali (rel_height delle opzioni). Scarti/duplicati di aggancio sono espliciti nei JSON. '
        'CV usa ddof=0 come AutoMIND; la precedente tabella sperimentale usava SD campionaria.\n\n'
        'I punti mancanti o non finiti non sono zero. Osservazioni senza due epoche complete '
        'restano nel denominatore e sono insufficienti. Nessun clipping dei rate negativi.\n\n'
        'Questo campione pilota misura discrepanze: non certifica equivalenza, copertura del prior, '
        'supporto del target, validita del posterior o correlazioni dei parametri. '
        'Selezione hash stratificata per run, senza scegliere i circuiti migliori.\n'+table,encoding='utf-8')
    return 0 if complete else 3


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--raw')
    p.add_argument('--out',required=True);p.add_argument('--options',required=True)
    p.add_argument('--base',default='/scratch1/fmanisi/automind_sara_test');p.add_argument('--limit',type=int,default=12)
    a=p.parse_args()
    if not 1<=a.limit<=60: raise ValueError('limit must be 1..60')
    if a.worker: worker(a.raw,a.options,a.out);return 0
    try: return audit(a)
    except Exception:
        Path(a.out).mkdir(parents=True,exist_ok=True)
        write(Path(a.out)/'run_status.json',dict(state='failed',error=traceback.format_exc()))
        raise


if __name__=='__main__': raise SystemExit(main())
