"""Freeze fresh IID 5D pairs, baseline weights and experimental observations."""
import argparse,copy,shutil
from pathlib import Path
import numpy as np
import common as c
import real_data
from pilot_core import load_scaling

def collect_seeds(value):
    found=set()
    if isinstance(value,dict):
        for key,item in value.items():
            if 'seed' in key and isinstance(item,int):found.add(item)
            if 'seeds' in key and isinstance(item,list):found.update(x for x in item if isinstance(x,int))
            found.update(collect_seeds(item))
    elif isinstance(value,list):
        for item in value:found.update(collect_seeds(item))
    return found

def make_plan(config,protocol,excluded,smoke=False):
    n,ntrain,nval=(96,64,16) if smoke else (8192,6144,1024)
    rng=np.random.default_rng(2026102401);units=c.prior_unit(config,n,rng);theta=c.physical(config,units)
    order=np.random.default_rng(2026102402).permutation(n);split=np.full(n,'test',dtype='<U10');split[order[:ntrain]]='train';split[order[ntrain:ntrain+nval]]='validation'
    used=set(excluded);srng=np.random.default_rng(2026102403)
    def seed():
        while True:
            value=int(srng.integers(300_000_000,2_000_000_000))
            if value not in used:used.add(value);return value
    test_ids=np.flatnonzero(split=='test');position={int(j):i for i,j in enumerate(test_ids)}
    dataset=[dict(key=f'data_{i:06d}',phase='dataset',id=i,split=str(split[i]),test_index=position.get(i),unit=u.tolist(),theta=v.tolist(),seed=seed()) for i,(u,v) in enumerate(zip(units,theta))]
    points=copy.deepcopy(protocol['numerical_points']);extra=c.physical(config,c.prior_unit(config,3,np.random.default_rng(2026102404)))
    points+=extra.tolist();points=points[:3] if smoke else points
    numerics=[]
    for i,point in enumerate(points):
        for mode,dt,fast in [('current',.05,True),('half_step',.025,True),('exact',.05,False)]:
            for repeat in range(2 if smoke else 3):numerics.append(dict(key=f'num_p{i}_{mode}_r{repeat}',phase='numerics',point=i,mode=mode,theta=point,seed=seed(),repeat=repeat,dt_ms=dt,fast=fast,save_trace=True))
    ppc=dict(n_iid=2 if smoke else 8,n_burst=2 if smoke else 8,oracle=2 if smoke else 8,synthetic_draws=3 if smoke else 6,real_draws=3 if smoke else 9,repeats=1 if smoke else 2,draws_per_fit=32 if smoke else 128)
    synthetic_max=(ppc['n_iid']+ppc['n_burst'])*(ppc['oracle']+3*ppc['synthetic_draws']*ppc['repeats']);real_max=8*3*ppc['real_draws']*ppc['repeats']
    return dict(schema=1,smoke=smoke,dataset=dataset,numerical=numerics,ppc=ppc,
                ppc_seed_pool=[seed() for _ in range(synthetic_max+real_max)],
                sample_seed_pool=[seed() for _ in range(2*n+32)],prior_seed_pool=[seed() for _ in range(32)],
                train_seeds=[194,4194,8194],epochs=8 if smoke else 300,
                budget=dict(dataset=n,numerical=len(numerics),synthetic_ppc=synthetic_max,real_ppc=real_max,total=n+len(numerics)+synthetic_max+real_max),
                numerical_rules=dict(relative_mean_rate=.05,relative_duration=.10,absolute_p_no_event=.5,standard_errors=3),
                excluded_seeds=sorted(excluded),split_counts={s:int(sum(split==s)) for s in ['train','validation','test']})

def freeze(source,out,smoke=False):
    package_sha=c.verify_package();source=Path(source).resolve();out=Path(out).resolve()
    if out.exists():raise FileExistsError('Use a fresh run directory')
    protocol=c.read(c.ROOT/'PROTOCOLLO.json');oldcfg,olddata,oldmodels,paths=load_scaling(source,protocol['legacy_source_signature'])
    config=protocol['config'];excluded=set(map(int,olddata['seed']))|set(protocol['previous_seed_exclusions'])
    for rel in ['inputs/design.json','ppc_plan.json']:excluded.update(collect_seeds(c.read(source/rel)))
    plan=make_plan(config,protocol,excluded,smoke)
    out.mkdir(parents=True);inp=out/'inputs';inp.mkdir()
    for name,path in zip(protocol['legacy_models'],paths):
        dest=inp/'legacy_models'/name;dest.mkdir(parents=True);shutil.copy2(path,dest/'posterior.pt');shutil.copy2(path.parent/'FIT_MANIFEST.json',dest/'FIT_MANIFEST.json')
    c.save_npz(inp/'legacy_reference.npz',train=olddata['features'][olddata['split']=='train'],validation=olddata['features'][olddata['split']=='validation'])
    targets=[]
    for target in protocol['targets']:
        dest=inp/'real'/target['id'];dest.mkdir(parents=True)
        shutil.copy2(c.ROOT/target['spikes_file'],dest/'spikes_window.npz');shutil.copy2(c.ROOT/target['source_file'],dest/'source.json')
        y,x,occ=real_data.measurement(dest/'spikes_window.npz',target,config)
        c.save_npz(dest/'observation.npz',rate_hz_per_channel=y,smooth_hz_per_channel=x,active_channels_100ms=occ)
        scenes=[]
        for label,gain in [('raw_gain1',1.),('peak_090',.9*target['frozen_gain0']),('peak_100',target['frozen_gain0']),('peak_110',1.1*target['frozen_gain0'])]:
            a=real_data.observed_array(y,gain,config);v,info,(t,rate,smooth)=c.extract37(a,config);trace,shape=c.plotted(t,rate,smooth,info)
            c.save_npz(dest/(label+'.npz'),trace=trace,shape=shape,features=v)
            scenes.append(dict(id=label,gain=gain,features=v.tolist(),detector=info,imposed_height_scale=label!='raw_gain1'))
        targets.append(dict(target,scenarios=scenes))
    contract=dict(config=config,protocol=protocol,targets=targets,feature_names=c.NAMES,legacy_config=oldcfg,legacy_models=protocol['legacy_models'],legacy_source_run=str(source),
                  legacy_model_hashes={name:c.digest(path) for name,path in zip(protocol['legacy_models'],paths)},engine_identity=c.identity(config),smoke=smoke,
                  warning='Shape matching is an outcome to assess, not a guarantee. Experimental data are development cases and their gain-normalized amplitudes are not independently validated.')
    c.write_json(inp/'contract.json',contract);c.write_json(inp/'plan.json',plan)
    files={p.relative_to(inp).as_posix():c.digest(p) for p in sorted(inp.rglob('*')) if p.is_file()}
    c.write_json(inp/'INPUT_MANIFEST.json',dict(files=files,signature=c.hash_value(dict(files=files,package_sha256=package_sha))))
    shutil.copytree(c.ROOT,out/'code',ignore=shutil.ignore_patterns('bin','__pycache__','runs'))
    (out/'STATUS.txt').write_text('prepared\n',encoding='utf-8')
    print(f"Prepared {out}\nFresh IID dataset: {plan['split_counts']}; budget {plan['budget']}; six fits",flush=True)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source-run',default=c.read(c.ROOT/'PROTOCOLLO.json')['legacy_source_run']);ap.add_argument('--out',required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();freeze(a.source_run,a.out,a.smoke)
