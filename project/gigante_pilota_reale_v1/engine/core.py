"""Versioned configuration, prior, compiler, and subprocess contracts. Units in names."""
from __future__ import annotations
import hashlib,json,os,shutil,subprocess,sys,time
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def write_json(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)

def config(path):
    c=json.loads(Path(path).read_text(encoding='utf-8'))
    for key in ['dt_ms','bin_ms','duration_s','timeout_s']:
        if not np.isfinite(c[key]) or c[key]<=0:raise ValueError(key)
    if c['burn_s']<0 or not 0<=c['e_fraction']<=1:raise ValueError('observation/burn')
    for a in [c['bin_ms']/c['dt_ms'],1000*c['burn_s']/c['bin_ms'],1000*c['duration_s']/c['bin_ms']]:
        if abs(a-round(a))>1e-7:raise ValueError('durations must divide into full bins')
    for name,(lo,hi,scale) in c['free'].items():
        if not np.isfinite([lo,hi]).all() or hi<=lo or scale not in ['log','linear'] or (scale=='log' and lo<=0):raise ValueError(name)
    return c

def identity(c):
    return hashlib.sha256((canonical(c)+''.join(digest(ROOT/p) for p in ['source/gigante_delgiudice.c','source/aggregate.c','features.py','core.py','dataset.py'])).encode()).hexdigest()

def build():
    out=ROOT/'bin';out.mkdir(exist_ok=True)
    cc=shutil.which(os.environ.get('CC','cc'))
    if cc:prefix=[cc]
    else:
        import importlib.util
        if not importlib.util.find_spec('ziglang'):raise RuntimeError('Install C compiler or ziglang, or set CC')
        import ziglang
        prefix=[str(Path(ziglang.__file__).parent/('zig.exe' if os.name=='nt' else 'zig')),'cc']
    suffix='.exe' if os.name=='nt' else ''
    cmds=[]
    for source,name in [('gigante_delgiudice.c','native'),('aggregate.c','aggregate'),('legacy_attachment.c','legacy')]:
        cmd=prefix+['-O3','-std=c99',str(ROOT/'source'/source),'-o',str(out/(name+suffix)),'-lm']
        env=os.environ.copy()
        for name_cache in ['ZIG_GLOBAL_CACHE_DIR','ZIG_LOCAL_CACHE_DIR']:
            env[name_cache]=str(out/name_cache.lower())
        tmp=out/'compile_tmp';tmp.mkdir(exist_ok=True)
        env.update(TMP=str(tmp),TEMP=str(tmp),TMPDIR=str(tmp))
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=240,env=env)
        if r.returncode:raise RuntimeError(r.stderr)
        cmds.append({'command':cmd,'sha256':digest(out/(name+suffix)),'stderr':r.stderr})
    write_json(out/'build.json',{'commands':cmds,'source_hashes':{p.name:digest(p) for p in (ROOT/'source').glob('*.c')},'compiler':subprocess.run(prefix+['--version'],capture_output=True,text=True).stdout})

def binary(name='aggregate'):
    p=ROOT/'bin'/(name+('.exe' if os.name=='nt' else ''))
    if not p.exists():raise RuntimeError('First run: python pipeline.py build')
    return p

@lru_cache(maxsize=1)
def _default_items():
    r=subprocess.run([str(binary('native')),'-d'],check=True,capture_output=True,text=True)
    return tuple((s.split('#')[1].split(':')[0].strip(),float(s.split('#')[0])) for s in r.stdout.splitlines())

def defaults():return dict(_default_items())

def base_params(c):
    p=defaults()
    if c['base']=='ringing_rare':
        for s in (ROOT/'source/ringing_rare.txt').read_text().splitlines():
            p[s.split('#')[1].split(':')[0].strip()]=float(s.split('#')[0])
    elif c['base']!='defaults':raise ValueError('unknown base')
    p.update(c['fixed'])
    return p

def prior_unit(c,n,rng):return rng.uniform(1e-7,1-1e-7,(n,len(c['free'])))
def physical(c,u):
    out=np.array(u,dtype=float,copy=True)
    for j,(lo,hi,sc) in enumerate(c['free'].values()):
        out[...,j]=np.exp(np.log(lo)+u[...,j]*np.log(hi/lo)) if sc=='log' else lo+u[...,j]*(hi-lo)
    return out
def to_unit(c,theta):
    out=np.array(theta,dtype=float,copy=True)
    for j,(lo,hi,sc) in enumerate(c['free'].values()):
        out[...,j]=(np.log(theta[...,j])-np.log(lo))/np.log(hi/lo) if sc=='log' else (theta[...,j]-lo)/(hi-lo)
    return out

def simulate(c,theta,seed,*,deterministic=False,fast=None,dt_ms=None,native=False):
    p=base_params(c);p.update(dict(zip(c['free'],map(float,theta))))
    p.update(seed=int(seed),T=1000*(c['burn_s']+c['duration_s']),dt=dt_ms or c['dt_ms'])
    steps=c['bin_ms']/p['dt']
    if abs(steps-round(steps))>1e-7:raise ValueError('bin/dt')
    if int(seed)!=seed or not 0<=seed<2**53:raise ValueError('seed exact integer')
    if not 0<=p['u_STD']<=1 or p['tau_ref']<=0 or p['nu_ext']<0:raise ValueError('physical params')
    if any(not np.isfinite(v) for v in p.values()):raise ValueError('nonfinite parameter')
    cmd=[str(binary('native' if native else 'aggregate')),'-e',str(c['n_e']),'-i',str(c['n_i']),'-k',str(c['k_e']),'-K',str(c['k_i']),'-x',','.join(map(repr,c['dend'])),'-q',str(c['kappa'])]
    if c['fast'] if fast is None else fast:cmd+=['-t']
    if deterministic:cmd+=['-D']
    env=os.environ.copy();env['GD_BIN_STEPS']=str(round(steps))
    started=time.perf_counter()
    r=subprocess.run(cmd,input='\n'.join(repr(p[k]) for k in defaults()),capture_output=True,text=True,env=env,timeout=c['timeout_s'])
    elapsed=time.perf_counter()-started
    if r.returncode or r.stderr.strip():raise RuntimeError(f'C status {r.returncode}: {r.stderr}')
    a=np.fromstring(r.stdout,sep=' ').reshape(-1,3)
    expected=round(p['T']/(p['dt'] if native else c['bin_ms']))
    if len(a)!=expected or not np.isfinite(a).all() or (a[:,1:]<0).any():raise ValueError('invalid output')
    # Output labels are right edges: full average over preceding bin. No missing steps.
    return a,{'seconds':elapsed,'seed':int(seed),'params':p,'command':cmd,'bin_steps':round(steps),'source_sha256':digest(ROOT/'source/gigante_delgiudice.c')}
