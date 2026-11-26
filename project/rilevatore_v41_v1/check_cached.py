"""Recalibration on frozen cached >0 channel occupancy, no raw input changes."""
import argparse
import json
from pathlib import Path
import numpy as np
from core import write,digest
import detector_v41 as d


def analyze(source,out):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    results=[]
    for folder in sorted((source/'recordings').iterdir()):
        with np.load(folder/'v4_traces.npz',allow_pickle=False) as z:
            counts=z['counts_uint8'];duration=len(z['t'])*.1
            if not np.array_equal((counts>0).sum(axis=0),z['occ']):raise ValueError('Cached occupancy mismatch')
        expected=json.loads((Path(__file__).parent/'INPUTS.json').read_text())
        if digest(folder/'v4_traces.npz')!=expected[folder.name]['v4_traces.npz']:raise ValueError('Changed cached inputs')
        if digest(folder/'v4_events.json')!=expected[folder.name]['v4_events.json']:raise ValueError('Changed v4 baseline')
        old=json.loads((folder/'v4_events.json').read_text())
        r=d.detect_counts(counts,duration)
        dest=out/'recordings'/folder.name;dest.mkdir(parents=True,exist_ok=True)
        write(dest/'v41_events.json',r['events']);write(dest/'v41_rejected.json',r['rejected'])
        write(dest/'v41_summary.json',r['summary'])
        np.savez_compressed(dest/'v41_traces.npz',t=r['t'],occ=r['occ'],z=r['z'],noise=r['noise'])
        row=dict(recording=folder.name,old_events=len(old),new_events=len(r['events']),
                 **r['summary'],cached_sha256=digest(folder/'v4_traces.npz'))
        results.append(row);write(out/'results.json',results)
        print(folder.name,'v4',len(old),'v4.1',len(r['events']),flush=True)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();analyze(a.source,a.out)
