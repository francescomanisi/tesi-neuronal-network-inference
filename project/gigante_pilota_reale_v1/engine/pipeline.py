#!/usr/bin/env python3
"""Explicit stages; no expensive action at import and no implicit HPC submission."""
import argparse,json,sys
from pathlib import Path
from core import config,build,write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['build','generate','train','validate','numerics','report','selftest','observe','infer','reference'])
    p.add_argument('--config',default='configs/paper4.json');p.add_argument('--out',default='runs/pilot');p.add_argument('--data');p.add_argument('--model');p.add_argument('--n',type=int,default=512);p.add_argument('--workers',type=int,default=4);p.add_argument('--limit-train',type=int);p.add_argument('--cases',type=int,default=32);p.add_argument('--ppc',type=int,default=12);p.add_argument('--numerical')
    p.add_argument('--input');p.add_argument('--kind',choices=['spikes','rate']);p.add_argument('--gain',type=float);p.add_argument('--channels',type=int)
    a=p.parse_args()
    if a.stage=='build':build();return
    if a.stage=='selftest':
        import unittest
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('tests'))
        if not result.wasSuccessful():raise SystemExit(1)
        return
    c=config(a.config)
    if a.stage=='reference':
        from reference import run
        if not a.model:p.error('--model required')
        r=run(c,a.model,a.out,a.ppc)
    elif a.stage=='observe':
        from observations import observe
        if not a.input or a.gain is None or not a.kind:p.error('--input, --gain, --kind required')
        r=observe(c,a.input,a.out,a.kind,a.gain,a.channels)
    elif a.stage=='infer':
        from observations import infer
        if not a.input or not a.data or not a.model:p.error('--input observation.json, --data, --model required')
        r=infer(c,a.input,a.data,a.model,a.out,ppc=a.ppc)
    elif a.stage=='generate':
        from dataset import generate
        r=generate(c,a.out,a.n,a.workers)
    elif a.stage=='train':
        from posterior import train
        if not a.data:p.error('--data required')
        r=train(c,a.data,a.out,a.limit_train)
    elif a.stage=='validate':
        from validation import evaluate
        if not a.data or not a.model:p.error('--data and --model required')
        r=evaluate(c,a.data,a.model,a.out,a.cases,n_ppc=a.ppc)
    elif a.stage=='numerics':
        from validation import numerics
        r=numerics(c,a.out,a.workers)
    else:
        from report import render
        render(c,a.out,a.model,a.numerical);return
    print(json.dumps({k:v for k,v in r.items() if k not in ['history','rows','ppc','config']},indent=2))

if __name__=='__main__':main()
