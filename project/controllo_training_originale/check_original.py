#!/usr/bin/env python3
import argparse
from copy import deepcopy
import json,os,pickle,pprint,sys,traceback,zipfile
from pathlib import Path
import numpy as np
import legacy_core as old
import audit_training as previous
import training_core as tc
from joint_screen import JointScreen,PROTOCOL


def check_archives(base,full=False):
 manifest=json.loads((Path(__file__).parent/'ARCHIVES.json').read_text())
 for name,entry in manifest.items():
  p=base/name
  if not p.is_file() or p.stat().st_size!=entry['bytes']:raise ValueError('Archivio assente/incompleto: '+str(p))
  with zipfile.ZipFile(p) as z:
   if z.getinfo(entry['csv']).file_size!=entry['csv_bytes']:raise ValueError('Contenuto ZIP diverso: '+name)
  if full and old.sha256(p)!=entry['sha256']:raise ValueError('SHA256 archivio diverso dal download verificato: '+name)
 return manifest


def preflight(base,project):
 previous.preflight(base,project)
 previous.load_official_modules()
 check_archives(base)
 print('Preflight riuscito: import AutoMIND e due archivi presenti. Hash integrali nel job.',flush=True)


def target_for_tables(base,out,ledger,params):
 analysis,ss=previous.load_official_modules()
 with zipfile.ZipFile(base/'heldout.zip') as z:
  if z.testzip() is not None:raise ValueError('Heldout CRC non valido')
  held_params=pickle.loads(z.read('heldout/3285553_MK1_params_dict_analysis_updated.pickle'))
  prior=pickle.loads(z.read('heldout/3285553_prior.pickle'))
  defaults=z.read('heldout/3285553_params_dict_default.pickle')
 (out/'provenance/heldout_params.txt').write_text(pprint.pformat(held_params),encoding='utf-8')
 (out/'provenance/heldout_default_params.pickle').write_bytes(defaults)
 differences={k:{'demo2':repr(params['params_analysis'].get(k)),'heldout':repr(held_params['params_analysis'].get(k))}
              for k in set(params['params_analysis'])|set(held_params['params_analysis'])
              if repr(params['params_analysis'].get(k))!=repr(held_params['params_analysis'].get(k))}
 old.write_json(out/'provenance/analysis_settings_comparison.json',differences)
 names=list(prior.names)
 contract=json.loads((Path(__file__).parent/'PRIOR_CONTRACT.json').read_text())
 if names!=contract['names']:raise ValueError('Ordine/nomi dei parametri del prior heldout diversi da Demo2')
 old.write_json(out/'provenance/heldout_prior.json',{'names':names,'representation':str(prior),
  'caution':'Heldout prior/configuration are supplied comparison metadata, not proof that each training batch used identical fixed parameters.'})
 spikes=old.load_recorded(base/previous.BENCH/'target/spikes_seconds.pickle',ledger)
 working=deepcopy(spikes);working['t_end']=200.1
 options=deepcopy(held_params)
 # These independent outputs are unused; burst settings are untouched.
 for k in ['do_spikes','do_psd','do_pca']:options['params_analysis'][k]=False
 options['params_analysis']['do_bursts']=True
 np.random.seed(20241121)
 result=analysis.compute_summary_features(working,options)
 frame=result['summary_bursts'];frame.to_csv(out/'target_training_summary.csv',index=False)
 if len(frame)!=1:raise ValueError('Target training senza una riga di burst')
 target=frame.iloc[0].to_dict()
 required=tc.TIMING+['burst_mean_fr_mean','burst_numsubpeaks_mean']
 if any(not np.isfinite(target.get(k,np.nan)) for k in required):raise ValueError('Target training feature mancanti/non finite')
 if any(target[k]<=0 for k in [tc.TIMING[0],tc.TIMING[2],tc.TIMING[3]]) or any(target[k]<0 for k in [tc.TIMING[1]]+required[4:]):raise ValueError('Target fuori dominio')
 old.write_json(out/'target_training_protocol.json',{'duration_s':200.1,'seed':20241121,'target':target,
  'method':'official compute_summary_features with heldout updated analysis configuration',
  'disabled_independent_outputs':['do_spikes','do_psd','do_pca'],'burst_settings_changed':False,
  'training_configuration_provenance_verified':False})
 return target,names


def execute(base,project,out):
 if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Usare il launcher Slurm')
 if out.resolve().parent!=(base/'controllo_training_originale').resolve():raise ValueError('Percorso output inatteso')
 (out/'execution.lock').open('x').close()
 (out/'provenance').mkdir()
 state={'state':'started','started':previous.utc(),'new_simulations':0,'new_training':False};ledger={};code=0
 old.write_json(out/'run_status.json',state)
 try:
  manifest=check_archives(base,full=True)
  ledger.update({str((base/n).resolve()):e['sha256'] for n,e in manifest.items()})
  old.write_json(out/'protocol.json',PROTOCOL);old.write_json(out/'input_archives.json',manifest)
  _,params,_,_,_=previous.prepare_target(base,out,ledger)
  target,names=target_for_tables(base,out,ledger,params)
  headers={n:tc.read_header(base/n,e['csv'])[0] for n,e in manifest.items()}
  required=names+tc.TIMING+['burst_mean_fr_mean','burst_numsubpeaks_mean','params_settings.sim_time','params_analysis.early_stopped','burst_num']
  for n,h in headers.items():
   if not set(required).issubset(h):raise ValueError('Colonne richieste mancanti: '+n)
  old.write_json(out/'heldout_reserved.json',{'columns':headers['heldout.zip'],'header_matches_training':headers['heldout.zip']==headers['training.zip'],
    'crc_checked':True,'phenotypes_not_used_for_selection':True,'rows_not_scored':True,
    'configuration_only_used_for_analysis_hypothesis':True})
  screen=JointScreen(target,names)
  def progress(n):
   if n%100000==0:
    print('Training: '+str(n)+' righe lette',flush=True)
    old.write_json(out/'progress.json',{'rows':n,'utc':previous.utc()})
  print('Inizio lettura completa del training dal file ZIP (7.81 GB non compressi).',flush=True)
  report,_=tc.analyze_table(base/'training.zip',manifest['training.zip']['csv'],names,{'250':target},progress,observer=screen)
  report['target_250s_field_note']='Legacy field name only: in this dedicated job target values are computed at 200.1 s; see target_training_protocol.json.'
  old.write_json(out/'training_statistics.json',report)
  joint,rows=screen.finish();old.write_json(out/'joint_results.json',joint)
  old.write_json(out/'training_candidates.json',rows);old.write_csv(out/'training_candidates.csv',rows)
  n=joint['gates']['primary']['joint']
  decision={'state':'coarse_joint_candidates_present' if n else 'no_coarse_joint_match_at_primary_limits',
   'primary_joint_rows':n,'full_profile_reproduced':None,'new_posterior_justified_automatically':False,
   'next':'Verify generation settings then consider small candidate resimulation' if n else 'Review feature-wise gaps and provenance; do not equate this result with model impossibility',
   'heldout_used_for_selection':False,'row_count':report['rows'],'expected_million_is_documentation_not_asserted':True}
  old.write_json(out/'decision.json',decision)
  state['state']='completed_for_review'
 except Exception as e:
  code=1;state.update(state='failed',exception=str(e));(out/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
 finally:
  changed=[]
  for p,h in ledger.items():
   try:
    if old.sha256(p)!=h:changed.append(p)
   except Exception:changed.append(p)
  if changed:code=2;state['state']='failed_input_changed'
  state.update(finished=previous.utc(),exit_code=code,changed_inputs=changed,protected_files=len(ledger))
  old.write_json(out/'provenance/protected_inputs.json',ledger);old.write_json(out/'run_status.json',state)
 return code


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=previous.BASE);p.add_argument('--project',type=Path,default=previous.PROJECT)
 p.add_argument('--output',type=Path);p.add_argument('--preflight',action='store_true');a=p.parse_args()
 if a.preflight:preflight(a.base,a.project)
 elif a.output:sys.exit(execute(a.base,a.project,a.output))
 else:p.error('--output o --preflight necessario')
