import json
import ast
import inspect
import os
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch
import numpy as np
import pandas as pd
import training_core as tc
import audit_training as audit
from collect_training import collect

TARGET=dict(zip(tc.TIMING,[24.,.2,1.5,1.4]))
TARGET.update(burst_mean_fr_mean=.3,burst_numsubpeaks_mean=2,burst_onset_time_mean=.1)
PARAMS=['parameter_'+str(i) for i in range(28)]


def frame(n=12):
    data={k:np.full(n,v) for k,v in TARGET.items()}
    data.update({k:np.ones(n) for k in PARAMS})
    data.update({'params_analysis.early_stopped':['False']*n,'params_settings.sim_time':[200.1]*n,
                 'params_settings.batch_seed':[10]*n,'params_settings.random_seed':np.arange(n),
                 'burst_num':[9]*n,'inference.type':['prior']*n,'x_o':['']*n})
    return pd.DataFrame(data)


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def run_table(self,df,sep=',',name='data.csv'):
        p=self.root/name;df.to_csv(p,index=False,sep=sep)
        with patch.object(tc,'CHUNK',4):return tc.analyze_table(p,None,PARAMS,{'250':TARGET})
    def test_counts_and_redundancy(self):
        r,s=self.run_table(frame())
        self.assertEqual(r['rows'],12);self.assertEqual(r['screenable'],12)
        self.assertEqual(r['rows_all_28_parameters_finite'],12)
        self.assertLess(r['onset_redundancy']['max_abs_width_minus_offset_minus_onset'],1e-12)
        self.assertEqual(len(s),12)
    def test_empty_and_zero_cv(self):
        d=frame(1);d['burst_interval_cv']=0
        r,_=self.run_table(d);self.assertEqual(r['screenable'],1)
        r,_=self.run_table(frame(0));self.assertEqual(r['rows'],0)
    def test_censored_unknown_short_invalid(self):
        d=frame(6);d.loc[0,'params_analysis.early_stopped']='True';d.loc[1,'params_analysis.early_stopped']='bad'
        d.loc[2,'params_settings.sim_time']=10;d.loc[3,'burst_width_mean']=-1;d.loc[4,'burst_num']=2
        r,_=self.run_table(d)
        self.assertEqual(r['screenable'],1);self.assertEqual(r['early_stopped'],1);self.assertEqual(r['early_stop_unknown'],1)
    def test_missing_stop_never_assumed_false(self):
        r,_=self.run_table(frame().drop(columns='params_analysis.early_stopped'))
        self.assertEqual(r['screenable'],0);self.assertEqual(r['early_stop_unknown'],12)
        self.assertEqual(r['feature_statistics']['burst_width_mean']['min_all'],1.5)
        self.assertIsNone(r['feature_statistics']['burst_width_mean']['min'])
    def test_semicolon_and_missing_extras(self):
        r,s=self.run_table(frame().drop(columns=['burst_mean_fr_mean','burst_numsubpeaks_mean']),';')
        self.assertEqual(r['screenable'],12)
        self.assertTrue(all('timing_and_coarse_morph_near' not in row['selected_by'] for row in s))
    def test_nonfinite_missing_parameters(self):
        d=frame().drop(columns=PARAMS[0]);d.loc[0,'burst_interval_mean']=np.nan
        r,_=self.run_table(d);self.assertEqual(r['screenable'],11);self.assertEqual(r['missing_parameters'],[PARAMS[0]])
    def test_duplicate_identifiers(self):
        d=frame();d.loc[11,'params_settings.random_seed']=0
        r,_=self.run_table(d);self.assertEqual(r['duplicate_batch_seed_pairs'],1)
    def test_source_classification(self):
        self.assertIn('posterior',tc.source_kind('/training/data.csv',{'inference.type':{'SNPE':5}}))
        self.assertIn('candidate',tc.source_kind('/training_prior_samples/training.zip!data.csv',{}))
        self.assertIn('heldout',tc.source_kind('/heldout.zip!data.csv',{}))
        self.assertEqual(tc.source_kind('/demo2_data/a.csv',{}),'unknown_training_membership')
    def test_zip_stream_no_extraction(self):
        p=self.root/'training.zip'
        with zipfile.ZipFile(p,'w') as z:z.writestr('training/data.csv',frame().to_csv(index=False))
        r,s=tc.analyze_table(p,'training/data.csv',PARAMS,{'250':TARGET})
        self.assertEqual(r['rows'],12);self.assertFalse((self.root/'training').exists())
    def test_unsafe_zip_member(self):
        for name in ['../bad.csv','/absolute.csv','C:/bad.csv','a\\b.csv']:
            self.assertFalse(tc.safe_member(name))
    def test_size_budget(self):
        p=self.root/'x.csv';frame().to_csv(p,index=False)
        with patch.object(tc,'MAX_TABLE_BYTES',10):
            with self.assertRaises(ValueError):tc.read_header(p)
    def test_uniform_reservoir_reproducible_and_extrema_exact(self):
        d=frame(100);d['burst_width_mean']=np.arange(100)+1
        with patch.object(tc,'RESERVOIR',5):
            r,s=self.run_table(d);rr,ss=self.run_table(d)
        self.assertEqual(r,rr);self.assertEqual(len(s),len(ss))
        self.assertEqual(r['feature_statistics']['burst_width_mean']['max'],100)
        self.assertEqual(r['feature_statistics']['burst_width_mean']['quantile_sample_n'],5)
    def test_non_summary_csv(self):
        r,s=self.run_table(pd.DataFrame({'hello':[1,2]}));self.assertEqual(r['state'],'not_a_four_feature_table')
    def test_scan_prunes_results_and_raw_utsa(self):
        for directory in ['datasets/training_prior_samples','env_automind','ricerca_circuiti','dati_.h5_nuovi']:
            folder=self.root/directory;folder.mkdir(parents=True);(folder/'example.csv').write_text('a,b\n')
        r=audit.scan([self.root]);self.assertEqual(len(r['files']),1)
    def test_summary_archive_detection(self):
        p=self.root/'training.zip'
        with zipfile.ZipFile(p,'w') as z:
            z.writestr('a.csv',frame().to_csv(index=False));z.writestr('batch_raw_data.hdf5','metadata only')
        tables,archives,raw=audit.discover_tables([{'path':str(p)}])
        self.assertEqual(len(tables),1);self.assertEqual(len(raw),0);self.assertEqual(len(archives[0]['members']),2)
    def test_collector_after_failure(self):
        (self.root/'run_status.json').write_text(json.dumps({'state':'failed','errors':['fixture']}))
        collect(self.root)
        self.assertTrue((self.root/'report_training_da_condividere.tar.gz').is_file())
        self.assertIn('nessuna conclusione',(self.root/'RAPPORTO.md').read_text(encoding='utf-8'))
    def test_no_training_simulation_or_inference_calls(self):
        tree=ast.parse(inspect.getsource(audit))
        calls={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
        self.assertFalse(calls & {'run_simulator','simulate_one','sample','fit','train','sample_from_posterior'})
    def test_driver_with_local_table_and_identical_copy(self):
        base=self.root/'base';project=self.root/'project'
        data=project/'datasets/training_prior_samples';data.mkdir(parents=True)
        original=data/'data.csv';frame().rename(columns=dict(zip(PARAMS,json.loads((Path(audit.__file__).parent/'PRIOR_CONTRACT.json').read_text())['names']))).to_csv(original,index=False)
        duplicate=base/'demo2_data';duplicate.mkdir(parents=True)
        (duplicate/'copy.csv').write_bytes(original.read_bytes())
        out=base/'verifica_training/test';out.mkdir(parents=True)
        def no_raw(paths,selected,params,ss,cal,profiles,out):
            (out/'raw_inventory.json').write_text(json.dumps({'files':[]}));return []
        with patch.dict(os.environ,{'SLURM_JOB_ID':'local_fixture'}),patch.object(audit,'preflight'),patch.object(audit,'documentation'),patch.object(audit,'prepare_target',return_value=({'250':TARGET},{},None,{},{})),patch.object(audit,'inspect_raw',side_effect=no_raw):
            rc=audit.run(base,project,out)
        self.assertEqual(rc,0)
        decision=json.loads((out/'decision.json').read_text())
        self.assertEqual(decision['training_path_candidates'],1);self.assertEqual(decision['analyzed_tables'],1)
        self.assertFalse(decision['model_impossibility_proven'])
        tables=json.loads((out/'table_results.json').read_text());self.assertEqual(len(tables),2)
        self.assertEqual(tables[1]['state'],'byte_identical_alias')
        collect(out)
        self.assertTrue((out/'report_training_da_condividere.tar.gz').is_file())
    def test_h5_links_rejected(self):
        try:import h5py
        except ImportError:self.skipTest('h5py non installato localmente')
        p=self.root/'raw.h5'
        with h5py.File(p,'w') as h:
            h.create_dataset('10/1/spikes/exc_spikes/0',data=np.array([1.,2.]))
            h['soft']=h5py.SoftLink('/10');h['external']=h5py.ExternalLink('absent.h5','/10')
            self.assertEqual(audit.hard_h5_object(h,'10/1/spikes/exc_spikes/0',h5py).shape,(2,))
            for path in ['soft/1','external/1']:
                with self.assertRaises(ValueError):audit.hard_h5_object(h,path,h5py)


if __name__=='__main__':unittest.main(verbosity=2)
