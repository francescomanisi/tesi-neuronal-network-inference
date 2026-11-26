"""Freeze source weights, data, real observations and random design before submission."""
from __future__ import annotations
import argparse,csv,shutil
from pathlib import Path
import numpy as np
import pilot_core as p
import real_data as real

def collect_seeds(obj):
    result=set()
    if isinstance(obj,dict):
        for key,value in obj.items():
            if key=='seed' and isinstance(value,int):result.add(value)
            elif key.endswith('seeds') and isinstance(value,list):result.update(x for x in value if isinstance(x,int))
            result.update(collect_seeds(value))
    elif isinstance(obj,list):
        for value in obj:result.update(collect_seeds(value))
    return result

def design(c,protocol,excluded,oldunit):
    rng=np.random.default_rng(protocol['design_seed']);srng=np.random.default_rng(protocol['seed_stream_seed'])
    used=set(excluded)
    def seed():
        while True:
            s=int(srng.integers(300_000_000,2_000_000_000))
            if s not in used:used.add(s);return s
    n=protocol['n_calibration']+protocol['n_audit'];u=p.prior_unit(c,n,rng)
    if any(np.any(np.all(oldunit==x,axis=1)) for x in u):raise ValueError('Configurazione gia usata')
    rows=[]
    for i,(unit,theta) in enumerate(zip(u,p.physical(c,u))):
        rows.append(dict(key=f'case_{i:04d}',split='calibration' if i<protocol['n_calibration'] else 'audit',unit=unit.tolist(),theta=theta.tolist(),seed=seed(),sample_seed=seed()))
    contexts=[r['key'] for r in rows if r['split']=='audit'][:protocol['n_audit_ppc']]
    contexts += [f"{t['id']}__{s}" for t in protocol['targets'] for s in ['raw_gain1','peak_090','peak_100','peak_110']]
    # Same C seed for raw/corrected paired draws; every context/draw/repeat is otherwise fresh.
    ppcseeds={key:[[seed() for _ in range(protocol['ppc_repeats'])] for _ in range(protocol['ppc_draws'])] for key in contexts}
    return dict(cases=rows,ppc_seeds=ppcseeds,real_sample_seeds={key:seed() for key in contexts if '__' in key},
                excluded_seed_count=len(excluded),excluded_seeds=sorted(excluded),
                new_simulation_seed_count=n+sum(len(x)*protocol['ppc_repeats'] for x in ppcseeds.values()),
                budget_max=n+2*len(contexts)*protocol['ppc_draws']*protocol['ppc_repeats'])

def prepare(source,out,smoke=False):
    source=Path(source).resolve();out=Path(out).resolve()
    if out.exists():raise FileExistsError('Usare un percorso nuovo: '+str(out))
    protocol=p.read(p.ROOT/'PROTOCOLLO.json')
    c,d,models,paths=p.load_scaling(source,protocol['source_signature'])
    if smoke:
        protocol.update(n_calibration=12,n_audit=8,n_audit_ppc=1,draws_per_component=32,ppc_draws=3,ppc_repeats=1)
    excluded=set(map(int,d['seed']))
    source_docs={rel:p.read(source/rel) for rel in ['inputs/design.json','ppc_plan.json','experiment_manifest.json']}
    for obj in source_docs.values():excluded.update(collect_seeds(obj))
    with (source/'independent_test.csv').open(newline='',encoding='utf-8') as f:
        records=list(csv.DictReader(f))
    if len(records)!=256:raise ValueError('Test indipendente sorgente diverso da 256 casi')
    excluded.update(int(r['seed']) for r in records)
    oldtest=np.array([[float(r[k]) for k in p.NAMES] for r in records])
    ids=np.flatnonzero(d['split']=='train');train=d['features'][ids]
    mean=np.asarray(models[0][2]['mean']);std=np.asarray(models[0][2]['std'])
    amplitude=real.amplitude_reference(train);oodref=real.ood_reference(train,oldtest,mean,std)
    plan=design(c,protocol,excluded,d['unit']);protocol['budget_max']=plan['budget_max']
    out.mkdir(parents=True);inp=out/'inputs';inp.mkdir()
    for name,src in zip(protocol['models'],paths):
        dest=inp/'models'/name;dest.mkdir(parents=True);shutil.copy2(src,dest/'posterior.pt')
        shutil.copy2(src.parent/'FIT_MANIFEST.json',dest/'FIT_MANIFEST.json')
    p.save_npz(inp/'source_data.npz',**d)
    shutil.copy2(source/'independent_test.csv',inp/'independent_test.csv')
    for rel,obj in source_docs.items():p.write_json(inp/'source_provenance'/rel,obj)
    targets=[]
    for t in protocol['targets']:
        folder=inp/'real'/t['id'];folder.mkdir(parents=True)
        shutil.copy2(p.ROOT/t['spikes_file'],folder/'spikes_window.npz')
        shutil.copy2(p.ROOT/t['source_file'],folder/'source.json')
        y,x,occ=real.measurement(folder/'spikes_window.npz',t,c)
        p.save_npz(folder/'observation.npz',rate_hz_per_channel=y,smooth_hz_per_channel=x,active_channels_100ms=occ)
        scenes=real.scenarios(y,x,amplitude,c,protocol['gain_multipliers'])
        for sc in scenes:sc['ood']=real.ood(sc['features'],train,mean,std,oodref)
        row=dict(t,scenarios=scenes,normalization_available=len(scenes)>1)
        targets.append(row)
    spec=dict(schema=1,config=c,models=protocol['models'],source_run=str(source),source_signature=protocol['source_signature'],
              engine_identity=p.identity(c),model_hashes={n:p.digest(f) for n,f in zip(protocol['models'],paths)},
              source_data_hash=p.digest(source/'data/dataset.npz'),source_training_n=len(ids),smoke=smoke,protocol=protocol,
              targets=targets,amplitude_reference_training_only_hz=amplitude,ood_reference=oodref,feature_names=p.NAMES,
              distance='RMS of log1p feature differences divided by first saved training scaler; all 18 features including availability flags')
    p.write_json(inp/'contract.json',spec);p.write_json(inp/'plan.json',plan)
    files={str(f.relative_to(inp)).replace('\\','/'):p.digest(f) for f in sorted(inp.rglob('*')) if f.is_file()}
    signature=p.hash_value(dict(files=files,engine_identity=p.identity(c)))
    p.write_json(inp/'INPUT_MANIFEST.json',dict(schema=1,files=files,signature=signature))
    # Static package snapshot; compilation is performed only inside the run copy.
    shutil.copytree(p.ROOT,out/'code',ignore=shutil.ignore_patterns('__pycache__','bin','runs','.pytest_cache'))
    p.write_json(out/'PREPARED.json',dict(signature=signature,budget_max=plan['budget_max'],smoke=smoke,code_manifest_sha256=p.digest(out/'code/MANIFEST_SHA256.json')))
    (out/'STATUS.txt').write_text('prepared\n',encoding='utf-8')
    print(f"Preparato: {out}\nBudget massimo: {plan['budget_max']} nuove simulazioni C; nessun training")
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source-run',default=p.read(p.ROOT/'PROTOCOLLO.json')['source_run']);ap.add_argument('--out',required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    prepare(a.source_run,a.out,a.smoke)
