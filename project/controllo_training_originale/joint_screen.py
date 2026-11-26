"""Frozen descriptive screening of TRAINING only, not a posterior or full waveform test."""
import numpy as np
import pandas as pd
from training_core import TIMING,bool_state

MORPH=['burst_mean_fr_mean','burst_numsubpeaks_mean']
PROTOCOL={'version':'original_training_1','duration_s':200.1,'chunksize':10000,
 'target':'Official Demo 2 recording, first 200.1 s; official simulation summary pipeline with heldout analysis settings.',
 'limits':{'timing_ratio':1.25,'cv_abs':.1,'mean_fr_ratio_abs':.1,'subpeaks_abs':1.},
 'factors':{'strict':.75,'primary':1.,'lenient':1.5},
 'selection':'Training only. 20 smallest worst normalized error over six features, 20 best timing, 20 uniform controls; deduplicate row IDs. No heldout phenotype selection.',
 'meaning':'Operational exploratory tolerances, not biological equivalence or calibrated probability. Aggregates cannot establish plateau/tail/rebound fidelity.',
 'provenance':'Heldout configuration supplied by authors is a comparison hypothesis for training, not proof of training-generation configuration.',
 'integrity':'ZIP SHA256 before/after, all training CSV bytes consumed, ZIP CRC checked by reader; no extraction of the 7.81 GB CSV.'}


class JointScreen:
 def __init__(self,target,parameters):
  self.target=target;self.parameters=parameters;self.counts={'rows':0,'temporal_eligible':0,'morph_invalid_or_missing':0,'joint_eligible':0}
  self.gates={name:{'timing':0,'morphology':0,'joint':0} for name in PROTOCOL['factors']}
  self.marginal={k:0 for k in TIMING+MORPH}
  self.best=pd.DataFrame();self.timing=pd.DataFrame();self.random=pd.DataFrame();self.rng=np.random.default_rng(2026092202)
 def __call__(self,frame):
  d=frame.copy();n=len(d);self.counts['rows']+=n
  a=d[TIMING].to_numpy(float);z=np.array([self.target[k] for k in TIMING])
  _,not_early=bool_state(d['params_analysis.early_stopped'])
  eligible=not_early&np.isclose(d['params_settings.sim_time'].to_numpy(float),200.1,rtol=0,atol=1e-6)&(d['burst_num'].to_numpy(float)>=3)
  eligible &= np.isfinite(d[self.parameters].to_numpy(float)).all(axis=1)
  eligible &= np.isfinite(a).all(axis=1)&(a[:,[0,2,3]]>0).all(axis=1)&(a[:,1]>=0)
  errors=np.full((n,4),np.inf)
  errors[eligible,0]=np.abs(np.log(a[eligible,0]/z[0]))/np.log(1.25)
  errors[eligible,1]=np.abs(a[eligible,1]-z[1])/.1
  for i in (2,3):errors[eligible,i]=np.abs(np.log(a[eligible,i]/z[i]))/np.log(1.25)
  m=d[MORPH].to_numpy(float);mz=np.array([self.target[k] for k in MORPH])
  valid_m=np.isfinite(m).all(axis=1)&(m>=0).all(axis=1)
  me=np.abs(m-mz)/np.array([.1,1.]);joint=eligible&valid_m
  for i,k in enumerate(TIMING):self.marginal[k]+=int((eligible&(errors[:,i]<=1)).sum())
  for i,k in enumerate(MORPH):self.marginal[k]+=int((joint&(me[:,i]<=1)).sum())
  self.counts['temporal_eligible']+=int(eligible.sum());self.counts['joint_eligible']+=int(joint.sum())
  self.counts['morph_invalid_or_missing']+=int((eligible&~valid_m).sum())
  for name,factor in PROTOCOL['factors'].items():
   t=eligible&(errors<=factor).all(axis=1);m_ok=joint&(me<=factor).all(axis=1)
   self.gates[name]['timing']+=int(t.sum());self.gates[name]['morphology']+=int(m_ok.sum());self.gates[name]['joint']+=int((t&m_ok).sum())
  d['worst_timing_error']=errors.max(axis=1)
  d['worst_joint_error']=np.maximum(errors.max(axis=1),me.max(axis=1))
  d.loc[~joint,'worst_joint_error']=np.inf
  d['uniform_priority']=self.rng.random(n)
  for attr,mask,key in [('best',joint,'worst_joint_error'),('timing',eligible,'worst_timing_error'),('random',joint,'uniform_priority')]:
   pool=pd.concat([getattr(self,attr),d.loc[mask]])
   setattr(self,attr,pool.sort_values([key,'_data_row'],kind='stable').head(20))
 def finish(self):
  selected={}
  for name,frame in [('joint',self.best),('timing',self.timing),('uniform',self.random)]:
   for row in frame.to_dict('records'):
    item=selected.setdefault(int(row['_data_row']),{**row,'selected_by':[]});item['selected_by'].append(name)
  return {'counts':self.counts,'gates':self.gates,'marginal_primary':self.marginal,'full_profile_tested':False,'heldout_used_for_selection':False},list(selected.values())
