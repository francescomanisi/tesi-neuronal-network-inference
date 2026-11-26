"""Complete CSV index, verified reuse discovery and bounded stratified sampling."""
from collections import Counter
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import feature_contract as fc
import json_safe
import native_core as core
import table_io

SEEDS = ['params_settings.random_seed','params_settings.batch_seed']
META = ['params_settings.sim_time','params_analysis.early_stopped']
SKIP = {'code','models','__pycache__','.git','.cache','node_modules','site-packages',
        'cython_cache','matplotlib_cache','cache','venv','.venv','env','mio_env','targets'}
EDGES = ([.5,2,8,32,128],[.05,.2,.5],[.1,.5,2],[.1,.5,2])


def finite(x):
    return float(x) if x is not None and math.isfinite(float(x)) else None


def stratum(values):
    if not all(v is not None and v > 0 for v in values):
        return 'missing_or_nonpositive_official_features'
    return '_'.join(str(int(np.searchsorted(e,v,side='right'))) for e,v in zip(EDGES,values))


def integer(x):
    try:
        if isinstance(x,(bool,np.bool_)): return False
        v=float(x)
        return math.isfinite(v) and v.is_integer() and 0 <= v <= 2**32-1
    except (TypeError,ValueError,OverflowError):
        return False


def connect(path):
    conn=sqlite3.connect(path)
    conn.row_factory=sqlite3.Row
    return conn


def index_table(output, table, stop=lambda:False):
    folder=Path(output)/'corpus'; folder.mkdir(parents=True,exist_ok=True)
    db=folder/'index.sqlite'; done=folder/'index_complete.json'
    pin=core.check(table['zip'],table['sha256'])
    contract={'zip':pin,'member':table['member'],'features':fc.FEATURES_4,'theta':fc.THETA_NAMES}
    prior=core.read(done)
    if prior is not None:
        if prior['contract'] != contract:
            raise core.TrialError('Dataset index contract changed')
        core.check(db,prior['database']['sha256'])
        return db,prior
    header,sep=table_io.read_header(pin['path'],table['member'])
    cols=fc.THETA_NAMES+SEEDS+META+fc.FEATURES_4
    if any(n not in header for n in cols):
        raise core.TrialError('Missing CSV columns: '+str(set(cols)-set(header)))
    import zipfile
    with zipfile.ZipFile(pin['path']) as z:
        if table.get('csv_bytes') is not None and z.getinfo(table['member']).file_size != table['csv_bytes']:
            raise core.TrialError('Unexpected published CSV byte size')
    conn=connect(db)
    try:
        conn.execute('CREATE TABLE IF NOT EXISTS rows (id INTEGER PRIMARY KEY, theta TEXT NOT NULL, random_seed INTEGER NOT NULL, batch_seed INTEGER NOT NULL, original TEXT NOT NULL, stratum TEXT NOT NULL, split TEXT NOT NULL)')
        counts=Counter(); seen=0
        with table_io.table_stream(pin['path'],table['member']) as stream:
            for chunk in pd.read_csv(stream,sep=sep,usecols=cols,chunksize=table_io.CHUNK,low_memory=False):
                if stop(): raise core.TrialError('Stopped during CSV indexing; safe to resume')
                start=seen; seen+=len(chunk); counts['rows_read']=seen
                _,not_early=table_io.bool_state(chunk[META[1]])
                for n in cols:
                    if n != META[1]: chunk[n]=pd.to_numeric(chunk[n],errors='coerce')
                records=[]
                for i,(_,row) in enumerate(chunk.iterrows()):
                    theta=row[fc.THETA_NAMES].to_numpy(dtype=float)
                    duration=float(row[META[0]])
                    if not not_early[i]: counts['excluded_early_or_unknown']+=1; continue
                    if not np.isfinite(duration) or not np.isclose(duration,fc.DURATION_S,rtol=0,atol=fc.DURATION_ATOL):
                        counts['excluded_duration']+=1; continue
                    if not np.isfinite(theta).all(): counts['excluded_theta']+=1; continue
                    if not all(integer(row[n]) for n in SEEDS): counts['excluded_seed']+=1; continue
                    original=[finite(row[n]) for n in fc.FEATURES_4]
                    records.append((start+i+1,json.dumps(theta.tolist()),int(row[SEEDS[0]]),int(row[SEEDS[1]]),
                                    json.dumps(original),stratum(original),fc.split_of(theta)))
                conn.executemany('INSERT OR REPLACE INTO rows VALUES (?,?,?,?,?,?,?)',records)
                conn.commit(); counts['eligible_metadata']+=len(records)
                if seen%100000==0: print('CSV indexed: '+str(seen)+'; eligible metadata: '+str(counts['eligible_metadata']),flush=True)
        actual=conn.execute('SELECT COUNT(*) FROM rows').fetchone()[0]
        if actual != counts['eligible_metadata']: raise core.TrialError('Index cardinality mismatch')
    finally:
        conn.close()
    result={'contract':contract,'counts':dict(counts),'database':core.check(db),
            'metadata_gate':'explicit not early; complete200.1s; finite theta28 and integer seeds',
            'original_feature_gate':False,'target_used':False}
    json_safe.write_json(done,result)
    json_safe.write_json(Path(output)/'INDICE_DATASET.json',{k:v for k,v in result.items() if k!='database'})
    return db,result


def decoded(row):
    return {'row_id':int(row['id']),'theta':json.loads(row['theta']),
            'random_seed':int(row['random_seed']),'batch_seed':int(row['batch_seed']),
            'original_features':json.loads(row['original']),'stratum':row['stratum'],'split':row['split']}


def discover(conn, roots, output, base, stop=lambda:False):
    output=Path(output).resolve(); base=Path(base).resolve()
    candidates={}; counts=Counter(); root_report=[]
    for supplied in roots:
        root=Path(supplied).resolve()
        if not root.is_relative_to(base): raise core.TrialError('Raw search outside authorized base')
        if not root.is_dir(): root_report.append({'path':str(root),'state':'missing'}); continue
        root_report.append({'path':str(root),'state':'scanned'})
        for directory,dirs,files in os.walk(root,followlinks=False):
            if stop(): raise core.TrialError('Stopped during raw inventory')
            here=Path(directory)
            dirs[:]=sorted(n for n in dirs if n not in SKIP and not (here/n).is_symlink()
                            and not (here/n).resolve().is_relative_to(output)
                            and not n.startswith('env_'))
            if here.resolve().is_relative_to(output): dirs[:]=[]; continue
            if 'identity.json' not in files or (here/'identity.json').is_symlink(): continue
            counts['identities_seen']+=1
            try:
                identity=core.read(here/'identity.json')
                if not isinstance(identity,dict): counts['not_dataset_identity']+=1; continue
                rid=identity.get('row_id')
                if not integer(rid) or int(rid)<1: counts['not_dataset_identity']+=1; continue
                record=conn.execute('SELECT * FROM rows WHERE id=?',(int(rid),)).fetchone()
                if record is None: counts['not_eligible_dataset_row']+=1; continue
                row=decoded(record)
                if not np.array_equal(identity.get('theta'),row['theta']) or any(
                        not integer(identity.get(n)) or int(identity[n])!=row[n] for n in ('random_seed','batch_seed')):
                    counts['metadata_mismatch']+=1; continue
                raw=here/'simulation_raw.pickle'; params=here/'params_input.pickle'
                if not raw.is_file() and identity.get('raw_path'):
                    raw=Path(identity['raw_path']); params=Path(identity.get('params_path',''))
                if not raw.is_file() or not params.is_file(): counts['missing_raw_or_params']+=1; continue
                if raw.is_symlink() or params.is_symlink() or any(not p.resolve().is_relative_to(base) for p in (raw,params)):
                    counts['unsafe_raw_path']+=1; continue
                candidate={'raw_path':str(raw.resolve()),'params_path':str(params.resolve()),
                           'source_identity_path':str((here/'identity.json').resolve())}
                old=candidates.get(row['row_id'])
                if old is None or candidate['raw_path']<old['raw_path']:
                    candidates[row['row_id']]=candidate
                if old is not None: counts['duplicates']+=1
            except (ValueError,TypeError,KeyError,OSError,json.JSONDecodeError):
                counts['unreadable_identity']+=1
    counts['matching_rows_with_raw']=len(candidates)
    report={'counts':dict(counts),'roots':root_report,
            'formats':'identity.json + simulation_raw.pickle + params_input.pickle; exact CSV row/theta/seeds; no unknown H5/NPZ conversion',
            'biological_validation':False}
    json_safe.write_json(output/'INVENTARIO_RAW.json',report)
    return candidates,report


def quotas(counts,budget):
    result={s:0 for s in counts}; remaining=min(max(0,int(budget)),sum(counts.values()))
    active=sorted(s for s,n in counts.items() if n>0)
    while remaining and active:
        for s in active:
            if remaining==0: break
            result[s]+=1; remaining-=1
        active=[s for s in active if result[s]<counts[s]]
    return result


def select_missing(conn,reused,budget,seed,stop=lambda:False):
    counts={r[0]:r[1] for r in conn.execute('SELECT stratum,COUNT(*) FROM rows GROUP BY stratum')}
    for rid in reused:
        s=conn.execute('SELECT stratum FROM rows WHERE id=?',(rid,)).fetchone()[0]
        counts[s]-=1
    allocated=quotas(counts,budget); heaps={s:[] for s,n in allocated.items() if n}
    for i,record in enumerate(conn.execute('SELECT * FROM rows ORDER BY id')):
        if i%10000==0 and stop(): raise core.TrialError('Stopped during stratified selection')
        rid=record['id']; s=record['stratum']; n=allocated.get(s,0)
        if rid in reused or not n: continue
        score=int.from_bytes(hashlib.sha256((str(seed)+':'+str(rid)).encode()).digest(),'big')
        entry=(-score,-rid,dict(record)); heap=heaps[s]
        if len(heap)<n: heapq.heappush(heap,entry)
        elif entry>heap[0]: heapq.heapreplace(heap,entry)
    chosen=[]
    for s,heap in heaps.items():
        for _,_,record in heap:
            row=decoded(record); row['inclusion_probability']=allocated[s]/counts[s]
            row['sample_weight']=1/row['inclusion_probability']; chosen.append(row)
    return sorted(chosen,key=lambda r:r['row_id']),{'missing_counts':counts,'new_quotas':allocated,
            'new_selected':len(chosen),'seed':seed,'target_used':False,
            'weighting':'inverse inclusion probability, reused rows inclusion1; inference still conditional on valid v43 outcomes'}


def prepare(output,cfg,stop=lambda:False):
    output=Path(output); old=core.read(output/'raw_plan.json')
    if old is not None:
        # Frozen selection: no new discovery or quota changes during resume.
        for item in old:
            path=output/'remeasured'/item['task']/'task_spec.json'
            if core.read(path)!=item: raise core.TrialError('Frozen task specification changed')
            for key in ('raw','params','source_identity'):
                if key in item: core.check(item[key]['path'],item[key]['sha256'])
        core.check(cfg['training_table']['zip'],cfg['training_table']['sha256'])
        return old
    db,index=index_table(output,cfg['training_table'],stop)
    conn=connect(db)
    try:
        found,inventory=discover(conn,cfg['raw_search_roots'],output,cfg['base'],stop)
        new,selection=select_missing(conn,found,cfg['max_new_simulations'],cfg['selection_seed'],stop)
        reused=[]
        for rid,paths in sorted(found.items()):
            row=decoded(conn.execute('SELECT * FROM rows WHERE id=?',(rid,)).fetchone())
            row.update(inclusion_probability=1.,sample_weight=1.,**paths); reused.append(row)
    finally:
        conn.close()
    plan=[]
    audit_ids={r['row_id'] for r in sorted(reused+new,key=lambda r:hashlib.sha256(('audit:'+str(r['row_id'])).encode()).digest())[:cfg.get('audit_trace_count',24)]}
    for row in sorted(reused+new,key=lambda r:r['row_id']):
        if stop(): raise core.TrialError('Stopped before sealing raw plan')
        task='riga_%07d'%row['row_id']; mode='reuse' if 'raw_path' in row else 'new'
        identity={k:row[k] for k in ('row_id','theta','random_seed','batch_seed','split')}
        identity['mode']=mode
        item={'task':task,'identity':identity,'original_features':row['original_features'],
              'stratum':row['stratum'],'inclusion_probability':row['inclusion_probability'],
              'sample_weight':row['sample_weight'],'keep_audit_trace':row['row_id'] in audit_ids}
        if mode=='reuse':
            for key,source in [('raw','raw_path'),('params','params_path'),('source_identity','source_identity_path')]:
                item[key]=core.check(row[source])
        folder=output/'remeasured'/task; folder.mkdir(parents=True,exist_ok=True)
        json_safe.write_json(folder/'identity.json',identity)
        json_safe.write_json(folder/'task_spec.json',item); plan.append(item)
    json_safe.write_json(output/'raw_plan.json',plan)
    json_safe.write_json(output/'SELEZIONE.json',{'source_counts':index['counts'],'reused':len(reused),
        'new':len(new),'total':len(plan),'maximum_new':cfg['max_new_simulations'],**selection})
    return plan
