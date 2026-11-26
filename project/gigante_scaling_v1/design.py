"""Freeze all budgets, source data and unseen test IDs before any new simulation."""
import argparse
import itertools
from pathlib import Path
import shutil
import numpy as np
from common import ROOT, read, digest, identity, physical, prior_unit, write_json, load_source

BAD_THETA = [3.578596591949463, 3.2723734378814697, 503.36613856694106, 30.207763671875]


def seeds(excluded, start=150_000_000):
    used = set(map(int, excluded))
    for s in range(start, 2**31):
        if s not in used:
            used.add(s); yield s
    raise ValueError('Semi esauriti')


def reference_theta(c):
    values = {}
    for line in (ROOT / 'engine/source/ringing_rare.txt').read_text().splitlines():
        values[line.split('#')[1].split(':')[0].strip()] = float(line.split('#')[0])
    return [values[k] for k in c['free']]


def make_design(c, d, smoke=False):
    extra, ntest, ntargets, draws, repeats, oracle, calibration = (24, 8, 2, 2, 2, 4, 64) if smoke else (3072, 256, 32, 8, 2, 16, 512)
    stream = seeds(d['seed'])
    extra_u = prior_unit(c, extra, np.random.default_rng(2026102301))
    test_u = prior_unit(c, ntest, np.random.default_rng(2026102302))
    if len(np.unique(np.vstack([d['unit'], extra_u, test_u]), axis=0)) != 1024 + extra + ntest:
        raise ValueError('Identita dei parametri sovrapposte fra gruppi')
    train = [dict(key=f'train_{i:06d}',phase='train', index=i, unit=u.tolist(), theta=physical(c,u).tolist(), seed=next(stream), save_trace=i<4) for i,u in enumerate(extra_u)]
    test = [dict(key=f'test_{i:06d}',phase='new_test', index=i, unit=u.tolist(), theta=physical(c,u).tolist(), seed=next(stream), save_trace=i<ntargets) for i,u in enumerate(test_u)]
    random_points = physical(c, prior_unit(c, 4, np.random.default_rng(2026102303)))
    points = [reference_theta(c), d['theta'][15].tolist(), d['theta'][61].tolist(), BAD_THETA] + random_points.tolist()
    numerical=[]
    for point, theta in enumerate(points[:1] if smoke else points):
        for mode, dt, fast in [('current',.05,True),('half_step',.025,True),('exact',.05,False)]:
            for rep in range(1 if smoke else 4):
                numerical.append(dict(key=f'numeric_p{point}_{mode}_r{rep}', phase='numerics', point=point, mode=mode, theta=theta, seed=next(stream), dt_ms=dt, fast=fast, save_trace=True))
    sizes = [1024,1036,1048] if smoke else [1024,2048,4096]
    train_seeds = [194,4194,8194]
    ppc_count = ntargets * (oracle + draws*repeats + 6*draws*repeats)
    return dict(schema=1, engine_identity=identity(c), smoke=smoke, sizes=sizes, train_seeds=train_seeds,
                numerical=numerical, extra_train=train, new_test=test, target_ids=list(range(ntargets)),
                ppc=dict(draws=draws,repeats=repeats,oracle=oracle,calibration_draws=calibration),
                epochs_override=5 if smoke else None, next_ppc_seed=next(stream),
                numerical_rules=dict(relative_mean_rate=.05,relative_duration=.10,absolute_p_no_event=.5,standard_errors=3),
                budget=dict(numerics=len(numerical),new_train=extra,new_test=ntest,ppc=ppc_count,total=len(numerical)+extra+ntest+ppc_count),
                note='Nuovo test IID separato; selezione bersagli per ID prima delle statistiche. No fit selection. Prior locale 4D invariato. Smoke non e un risultato scientifico.')


def freeze(source, out, smoke=False):
    source=Path(source).resolve();out=Path(out).resolve()
    if out.exists() or not out.is_relative_to((ROOT/'runs').resolve()):
        raise ValueError('Usare una nuova cartella in questo pacchetto/runs')
    if (source/'STATUS.txt').read_text().strip() != 'complete':
        raise ValueError('Il run originale deve essere completo')
    files = read(ROOT/'MANIFEST_SHA256.json')['files']
    for name, sha in files.items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or digest(path)!=sha:
            raise ValueError('File pacchetto mancante/modificato: '+name)
    needed={'dataset.npz':'data/dataset.npz','data_manifest.json':'data/manifest.json','posterior.pt':'model/posterior.pt','training.json':'model/training.json'}
    for name in needed.values():
        if not (source/name).is_file(): raise FileNotFoundError(source/name)
    out.mkdir(parents=True); inp=out/'inputs'; inp.mkdir()
    for dest, src in needed.items():shutil.copy2(source/src,inp/dest)
    c,d,ck=load_source(inp)
    design=make_design(c,d,smoke)
    write_json(inp/'design.json',design)
    write_json(inp/'INPUT_MANIFEST.json',dict(source_run=str(source),files={p.name:digest(p) for p in inp.iterdir() if p.is_file()}))
    code=out/'code';code.mkdir()
    for name in files:
        path=code/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,path)
    shutil.copy2(ROOT/'MANIFEST_SHA256.json',code/'MANIFEST_SHA256.json')
    (out/'STATUS.txt').write_text('prepared\n',encoding='utf-8')
    print(f"Input verificati; {len(files)} file congelati; budget {design['budget']}",flush=True)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-run',required=True);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    print(freeze(a.source_run,a.out,a.smoke))
