"""Frozen AutoMEA default Max Interval methods, explicit adapter and edge patch.

No pretrained model inference. See PROTOCOLLO.md and upstream MIT license.
"""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
CLOCK=10000
METHODS=['reverbs_params_default','_detect_reverbs','_detect_bursts','detect_net',
         'convert_binary_to_timestamps','_convert_binary_reverb_to_timestamp']

def load_class(fixed=False,fast=False):
    source=(ROOT/'automea_upstream.py').read_text(encoding='utf-8')
    expected=json.loads((ROOT/'upstream_provenance.json').read_text())['sha256']
    if hashlib.sha256((ROOT/'automea_upstream.py').read_bytes()).hexdigest()!=expected:
        raise ValueError('Upstream source hash mismatch')
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Analysis')
    chunks=[]
    for name in METHODS:
        node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
        body='\n'.join(source.splitlines()[node.lineno-1:node.end_lineno])
        if fixed and name=='detect_net':
            old='        netBursts_copy = []'
            assert body.count(old)==1
            body=body.replace(old,'        netBursts_copy = netBursts[:1]')
            old='        for k, netburst in enumerate(netBursts):'
            assert body.count(old)==1
            body=body.replace(old,'        if alreadyInBurst:\n            netBursts[-1][-1] = len(howMuchIsBursting)-1\n\n'+old)
        if fixed and name=='_convert_binary_reverb_to_timestamp':
            old='        return reverbs_'
            assert body.count(old)==1
            body=body.replace(old,'        if start_reverb:\n            reverbs_[-1].append(len(input_binary)-1)\n'+old)
        if fast and name=='detect_net':
            # Equivalent lookup of the first index satisfying each source loop.
            # Prevent quadratic rescans over a tonic background. Verified against
            # literal source on dense synthetic arrays, both edge modes.
            old='        for k, netburst in enumerate(netBursts):'
            body=body.replace(old,'        below_two = np.flatnonzero(howMuchIsBursting < 2)\n        below_one = np.flatnonzero(howMuchIsBursting < 1)\n'+old)
            start=body.index('            for i in range(startNetBurst, 0, -1):')
            stop=body.index('            ## starting at the end',start)
            body=body[:start]+'''            k0 = np.searchsorted(below_two, startNetBurst, side='right')-1
            if k0 >= 0 and below_two[k0] > 0:
                netBursts[k][0] = int(below_two[k0])
'''+body[stop:]
            start=body.index('            for i in range(endNetBurst, len(howMuchIsBursting)):')
            stop=body.index('        netBursts_copy =',start)
            body=body[:start]+'''            k1 = np.searchsorted(below_one, endNetBurst, side='left')
            if k1 < len(below_one):
                netBursts[k][-1] = int(below_one[k1])

'''+body[stop:]
        chunks.append(body)
    namespace={'np':np}
    exec(compile('class Analysis:\n'+'\n\n'.join(chunks)+'\n',str(ROOT/'automea_upstream.py'),'exec'),namespace)
    return namespace['Analysis']

class SumOnly:
    """Exact sum of channel masks, without materializing all channel masks.

    The upstream detector only calls np.sum(axis=0) and len(binary[1]).
    """
    def __init__(self,counts):self.counts=counts
    def __array_function__(self,func,types,args,kwargs):
        if func is np.sum and kwargs.get('axis')==0:return self.counts
        raise TypeError('Unsupported upstream array operation')
    def __getitem__(self,index):
        if index!=1:raise IndexError(index)
        return self.counts

def channel_events(trains,duration):
    obj=load_class()();obj.reverbs_params={};obj.reverbs_params_default()
    obj.bursts_params={'min_interval_between':300}
    n=int(np.ceil(duration*CLOCK)); reverbs=[];bursts=[];conversion=[]
    for train in trains:
        x=np.asarray(train,dtype=float)
        if not np.isfinite(x).all() or (x<0).any() or (x>=duration).any() or (np.diff(x)<0).any():
            raise ValueError('Invalid spike train')
        ticks=np.floor(x*CLOCK).astype(np.int64)
        if (ticks>=n).any():raise ValueError('Clock conversion out of bounds')
        # Pass list: source works on original timestamps. Retain coincident spikes.
        re=obj._detect_reverbs(ticks.tolist());bu=obj._detect_bursts(re)
        reverbs.append(re);bursts.append(bu)
        conversion.append(dict(spikes=len(x),coincident_ticks=len(ticks)-len(np.unique(ticks)),
                               max_floor_error_s=float(np.max(x-ticks/CLOCK)) if len(x) else 0.))
    return reverbs,bursts,conversion

def summed_masks(intervals,n):
    delta=np.zeros(n+1,dtype=np.int16)
    for channel in intervals:
        previous=-1
        for pair in channel:
            if len(pair)!=2:raise ValueError('Invalid channel interval')
            a,b=map(int,pair)
            if not 0<=a<=b<n or a<=previous:raise ValueError('Overlapping/out-of-range intervals')
            delta[a]+=1;delta[b+1]-=1;previous=b
    np.cumsum(delta[:-1],dtype=np.int16,out=delta[:-1])
    return delta[:-1]

def network(counts,active_count,fixed=False,start_fraction=None,end_fraction=None):
    if active_count==0:
        return [],dict(start_channels=None,end_channels=None,reason='no_active_channels')
    obj=load_class(fixed,fast=True)();obj.active_channels=list(range(active_count))
    obj.bursts_binary=SumOnly(counts)
    start=None if start_fraction is None else max(2,int(np.ceil(start_fraction*active_count)))
    end=None if end_fraction is None else max(1,int(np.ceil(end_fraction*active_count)))
    obj.detect_net('bursts',minChannelsParticipating=start,minSimultaneousChannels=end)
    result=obj.net_bursts
    settings=dict(start_channels=int(np.ceil(2/3*active_count)) if start is None else start,
                  end_channels=int(np.ceil(.5*active_count)) if end is None else end,
                  fixed_edges=fixed)
    return result,settings

def interval_rows(intervals,counts,duration):
    rows=[]
    for v in intervals:
        if len(v)!=2:
            rows.append(dict(start_s=float(v[0]/CLOCK),end_s=None,peak_s=None,
                             status='upstream_unclosed_interval',right_censored=True));continue
        a,b=map(int,v)
        if not 0<=a<=b<len(counts):raise ValueError('Invalid network interval')
        peak=a+int(np.argmax(counts[a:b+1]))
        rows.append(dict(start_s=a/CLOCK,end_s=b/CLOCK,peak_s=peak/CLOCK,
                         peak_bursting_channels=int(counts[peak]),duration_s=(b-a)/CLOCK,
                         left_censored=a==0,right_censored=b==len(counts)-1,status='ok'))
    return rows
