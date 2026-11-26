"""Ispezione a blocchi di tabelle AutoMIND. Nessun simulatore o posterior."""
import csv
import hashlib
import io
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import zipfile
import numpy as np
import pandas as pd

TIMING = ['burst_interval_mean', 'burst_interval_cv', 'burst_width_mean', 'burst_offset_time_mean']
EXTRA = ['burst_peak_fr_mean', 'burst_peak_fr_std', 'burst_onset_time_mean',
         'burst_numsubpeaks_mean', 'burst_mean_fr_mean', 'burst_corr_mean',
         'burst_width_std', 'burst_offset_time_std']
META = ['params_settings.batch_seed','params_settings.random_seed','params_settings.sim_time',
        'params_analysis.early_stopped','burst_num','x_o','inference.type','infer.log_prob']
MAX_TABLE_BYTES = 10 * 1024**3
CHUNK = 10000
RESERVOIR = 5000
TOP = 20


def safe_member(name):
    p = PurePosixPath(name)
    return not p.is_absolute() and '..' not in p.parts and '\\' not in name and ':' not in name


@contextmanager
def table_stream(path, member=None):
    if member:
        if not safe_member(member): raise ValueError('Percorso ZIP non sicuro')
        with zipfile.ZipFile(path) as z:
            info=z.getinfo(member)
            if info.file_size > MAX_TABLE_BYTES: raise ValueError('CSV nello ZIP oltre limite')
            if info.flag_bits & 1: raise ValueError('ZIP cifrato')
            with z.open(info) as raw:
                with io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as f: yield f
    else:
        if Path(path).stat().st_size > MAX_TABLE_BYTES: raise ValueError('CSV oltre limite')
        with Path(path).open(encoding='utf-8-sig', newline='') as f: yield f


def read_header(path, member=None):
    with table_stream(path, member) as f:
        line=f.readline(256000)
    if len(line)>=256000: raise ValueError('Header troppo lungo')
    delimiter=';' if line.count(';')>line.count(',') else ','
    header=next(csv.reader([line], delimiter=delimiter))
    if len(set(header))!=len(header): raise ValueError('Colonne duplicate')
    return header,delimiter


def bool_state(series):
    values=series.astype(str).str.strip().str.lower()
    yes=values.isin(['true','1','1.0'])
    no=values.isin(['false','0','0.0'])
    return yes.to_numpy(),no.to_numpy()


def source_kind(label, counts):
    name=label.lower().replace('\\','/')
    if 'discovered_posterior_samples' in name: return 'posterior_samples_by_path'
    values=[k.lower() for k in counts.get('inference.type',{}) if k.lower() not in ('nan','none','')]
    if any(any(s in v for s in ('posterior','npe','nle','snpe')) for v in values):
        return 'posterior_or_inference_samples_by_metadata'
    if 'heldout' in name or 'held_out' in name: return 'heldout_by_path_not_training'
    if 'training_prior_samples' in name or '/training.zip!' in name or '/training/' in name:
        return 'training_candidate_by_path_requires_provenance'
    if values and all(v=='prior' for v in values): return 'prior_samples_metadata_training_membership_unverified'
    return 'unknown_training_membership'


def row_distances(values, target):
    """Screening descrittivo; non soglia di equivalenza ne likelihood."""
    a=values[TIMING].to_numpy(float); z=np.array([target[k] for k in TIMING])
    valid=np.isfinite(a).all(axis=1)&(a[:,[0,2,3]]>0).all(axis=1)&(a[:,1]>=0)
    score=np.full(len(a),np.inf)
    score[valid]=(np.abs(np.log(a[valid][:,[0,2,3]]/z[[0,2,3]])).sum(axis=1)/np.log(1.25)
                  +np.abs(a[valid,1]-z[1])/.1)/4
    return score,valid


def analyze_table(path, member, parameters, targets, progress=lambda n:None, observer=None):
    header,sep=read_header(path,member)
    if not set(TIMING).issubset(header):
        return {'state':'not_a_four_feature_table','header':header},[]
    columns=list(dict.fromkeys([k for k in parameters+TIMING+EXTRA+META if k in header]))
    numeric=[k for k in columns if k not in ('x_o','inference.type','params_analysis.early_stopped')]
    count=0; eligible_count=0; unknown_stop=0; early_count=0; short_count=0; bad_time=0
    stats={k:{'finite_all':0,'finite_screenable':0,'min_all':None,'max_all':None,'min':None,'max':None,'target_250s':targets['250'][k] if k in targets['250'] else None} for k in TIMING+EXTRA if k in header}
    parameter_stats={k:{'finite':0,'min':None,'max':None} for k in parameters if k in header}
    cats={k:Counter() for k in ('x_o','inference.type') if k in header}
    onset_max=0.;onset_n=0;keys_seen=set();duplicate_ids=0
    best_t=pd.DataFrame();best_m=pd.DataFrame();sample=pd.DataFrame()
    rng=np.random.default_rng(2026092201)
    parameter_complete=0
    with table_stream(path,member) as stream:
        for chunk in pd.read_csv(stream,sep=sep,usecols=columns,chunksize=CHUNK,low_memory=False):
            size=len(chunk); chunk['_data_row']=np.arange(count,count+size)+1
            for k in numeric:chunk[k]=pd.to_numeric(chunk[k],errors='coerce')
            if observer is not None:observer(chunk)
            for k in cats:
                for value,n in chunk[k].fillna('<missing>').astype(str).value_counts().items():
                    key=value if value in cats[k] or len(cats[k])<100 else '<other_values>'
                    cats[k][key]+=int(n)
            if 'params_analysis.early_stopped' in header:
                early,not_early=bool_state(chunk['params_analysis.early_stopped'])
            else:early=np.zeros(size,bool);not_early=np.zeros(size,bool)
            unknown=~(early|not_early)
            duration=chunk.get('params_settings.sim_time',pd.Series(np.nan,index=chunk.index)).to_numpy(float)
            long_enough=np.isfinite(duration)&(duration>=200)
            num_bursts=chunk.get('burst_num',pd.Series(np.nan,index=chunk.index)).to_numpy(float)
            distance,valid=row_distances(chunk,targets['250'])
            eligible=not_early&long_enough&(num_bursts>=3)&valid
            # Unknown metadata remains counted; no assumption that it is a completed simulation.
            count+=size;eligible_count+=int(eligible.sum());early_count+=int(early.sum())
            unknown_stop+=int(unknown.sum());short_count+=int((np.isfinite(duration)&~long_enough).sum());bad_time+=int((~valid).sum())
            if set(parameters).issubset(header):parameter_complete+=int(np.isfinite(chunk[parameters].to_numpy(float)).all(axis=1).sum())
            for k,s in parameter_stats.items():
                a=chunk[k].to_numpy(float);a=a[np.isfinite(a)];s['finite']+=len(a)
                if len(a):
                    s['min']=float(min(a.min(),s['min'])) if s['min'] is not None else float(a.min())
                    s['max']=float(max(a.max(),s['max'])) if s['max'] is not None else float(a.max())
            for k,s in stats.items():
                a=chunk[k].to_numpy(float); good=np.isfinite(a);b=a[good&eligible]
                s['finite_all']+=int(good.sum());s['finite_screenable']+=len(b)
                if good.any():
                    s['min_all']=float(min(a[good].min(),s['min_all'])) if s['min_all'] is not None else float(a[good].min())
                    s['max_all']=float(max(a[good].max(),s['max_all'])) if s['max_all'] is not None else float(a[good].max())
                if len(b):
                    s['min']=float(min(b.min(),s['min'])) if s['min'] is not None else float(b.min())
                    s['max']=float(max(b.max(),s['max'])) if s['max'] is not None else float(b.max())
            if 'burst_onset_time_mean' in header:
                difference=(chunk['burst_width_mean']-chunk['burst_offset_time_mean']-chunk['burst_onset_time_mean']).to_numpy(float)
                finite=np.isfinite(difference);onset_n+=int(finite.sum())
                if finite.any():onset_max=max(onset_max,float(np.abs(difference[finite]).max()))
            if set(META[:2]).issubset(header):
                for batch,seed in chunk[META[:2]].to_numpy(float):
                    if np.isfinite([batch,seed]).all():
                        key=(float(batch),float(seed))
                        duplicate_ids+=int(key in keys_seen);keys_seen.add(key)
            # Each eligible row receives an independent random priority: uniform reservoir.
            pool=chunk.loc[eligible].copy();pool['timing_screen_distance']=distance[eligible]
            pool['_uniform_priority']=rng.random(len(pool))
            morph_keys=[k for k in ('burst_mean_fr_mean','burst_numsubpeaks_mean') if k in header and np.isfinite(targets['250'].get(k,np.nan))]
            pool['coarse_morph_distance']=np.inf
            if len(morph_keys)==2:
                m=pool[morph_keys].to_numpy(float);z=np.array([targets['250'][k] for k in morph_keys])
                valid_m=np.isfinite(m).all(axis=1)
                scales=np.array([.1,max(1,abs(z[1]))])
                pool.loc[valid_m,'coarse_morph_distance']=(np.abs(m[valid_m]-z)/scales).mean(axis=1)
            pool['joint_screen_distance']=pool['timing_screen_distance']+pool['coarse_morph_distance']
            best_t=pd.concat([best_t,pool]).sort_values(['timing_screen_distance','_data_row'],kind='stable').head(TOP)
            best_m=pd.concat([best_m,pool[np.isfinite(pool['joint_screen_distance'])]]).sort_values(['joint_screen_distance','_data_row'],kind='stable').head(TOP) if len(pool) or len(best_m) else best_m
            sample=pd.concat([sample,pool]).sort_values('_uniform_priority',kind='stable').head(RESERVOIR)
            progress(count)
    for k,s in stats.items():
        a=sample[k].to_numpy(float) if k in sample else np.array([]);a=a[np.isfinite(a)]
        s['quantiles_approx_uniform_sample']=np.quantile(a,[.05,.5,.95]).tolist() if len(a) else None
        s['quantile_sample_n']=len(a)
        z=s['target_250s'];s['target_in_marginal_range']=bool(s['min']<=z<=s['max']) if z is not None and np.isfinite(z) and s['min'] is not None else None
    label=str(path)+('!'+member if member else '')
    report={'state':'analyzed','label':label,'header':header,'rows':count,'screenable':eligible_count,
        'early_stopped':early_count,'early_stop_unknown':unknown_stop,'duration_below_200':short_count,'invalid_temporal_features':bad_time,
        'missing_parameters':[k for k in parameters if k not in header],'rows_all_28_parameters_finite':parameter_complete,
        'parameter_ranges_native_CSV_units_not_assumed_SI':parameter_stats,
        'categorical_metadata':{k:dict(v) for k,v in cats.items()},'duplicate_batch_seed_pairs':duplicate_ids,
        'source_kind':source_kind(label,cats),'feature_statistics':stats,
        'onset_redundancy':{'finite_rows':onset_n,'max_abs_width_minus_offset_minus_onset':onset_max if onset_n else None},
        'quantiles':'Uniform reservoir of up to 5000 screenable rows; min/max and counts are exact over parsed rows.',
        'screening_not_full_profile_validation':True}
    selected={}
    for reason,frame in [('timing_near',best_t),('timing_and_coarse_morph_near',best_m),('uniform_control',sample.head(TOP))]:
        for row in frame.to_dict('records'):
            key=int(row['_data_row']);item=selected.setdefault(key,{**row,'selected_by':[],'table':label})
            item['selected_by'].append(reason)
    return report,list(selected.values())
