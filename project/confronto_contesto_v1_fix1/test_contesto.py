import unittest,copy,json
from pathlib import Path
import numpy as np
import detector_contesto as dc
import null_contesto
import run_confronto as rc
from unittest.mock import patch


def proposal(t=100.05):
    return dict(peak_s=t,start_s=t-.2,end_s=t+.2,scale='breve')


class ContextContracts(unittest.TestCase):
    def inspect(self,x,t=100.05):return dc.inspect(x,200.1,proposals=[proposal(t)])

    def test_single_unit_excess_not_network(self):
        x=np.zeros((20,2001));x[0,998:1004]=8
        r=self.inspect(x)
        self.assertFalse(r['candidates'][0]['eligible'])
        self.assertEqual(dc.apply(r,dict(kappa=0))['events'],[])
        for q in r['candidates'][0]['tests']:
            if q.get('testable'):self.assertLessEqual(q['neff'],1.)

    def test_multichannel_transient_vs_sustained_step(self):
        transient=np.zeros((20,2001));transient[:,998:1004]=1
        step=np.zeros_like(transient);step[:,1000:]=1
        burst=self.inspect(transient);state=self.inspect(step)
        self.assertGreater(burst['candidates'][0]['best']['score'],10.)
        self.assertTrue(burst['candidates'][0]['eligible'])
        self.assertFalse(state['candidates'][0]['eligible'])

    def test_missing_context_is_not_testable(self):
        x=np.zeros((20,2001));x[:10,:3]=1
        r=self.inspect(x,.05)
        self.assertEqual(r['candidates'][0]['reason'],'not_testable')
        self.assertTrue(all(not t['testable'] for t in r['candidates'][0]['tests']))

    def test_fixed_cutoff_nested_and_multiscale_dedup_before_cut(self):
        x=np.zeros((20,2001));x[:10,997:1004]=1
        proposals=[proposal(100.05),proposal(100.15),dict(proposal(100.05),scale='lunga')]
        r=dc.inspect(x,200.1,proposals=proposals)
        self.assertEqual(len(r['preselected']),1)
        self.assertEqual(len(r['candidates'][0]['tests']),4)
        self.assertEqual(len(r['candidates'][2]['tests']),3)
        low=dc.apply(r,dict(kappa=0));high=dc.apply(r,dict(kappa=1000))
        self.assertEqual(len(low['events']),1);self.assertEqual(high['events'],[])
        self.assertEqual(r['preselected'],[low['events'][0]['context_candidate_index']])

    def test_calibration_rate_accounts_for_all_selected_durations(self):
        config=copy.deepcopy(dc.CONFIG)
        records=[dict(duration_s=600,config=config,preselected=[0,1,2],
                       candidates=[dict(best=dict(score=s)) for s in (2.,4.,6.)])]
        model=dc.calibrate(records,.1)
        self.assertEqual(model['kappa'],4.)
        self.assertEqual(model['observed_calibration_events'],1)
        self.assertLessEqual(model['observed_calibration_rate'],.1)
        # Unrelated truth/CV cannot alter calibration.
        records[0].update(truth=[1,2,3],cv=100,desired_count=999)
        self.assertEqual(model,dc.calibrate(records,.1))
        with self.assertRaises(ValueError):dc.calibrate(records,-1)
        with self.assertRaises(ValueError):dc.calibrate([])

    def test_context_model_not_refitted_and_configuration_mismatch_rejected(self):
        x=np.zeros((20,2001));x[:8,998:1004]=1
        r=self.inspect(x);m=dict(kappa=4,config=copy.deepcopy(dc.CONFIG))
        before=copy.deepcopy(m)
        with patch.object(dc,'calibrate',side_effect=AssertionError('No per-record fit')):
            out=dc.apply(r,m)
        self.assertEqual(m,before);self.assertEqual(out['summary']['P_threshold_short'],4)
        m['config']['guard_s']=.9
        with self.assertRaises(ValueError):dc.apply(r,m)

    def test_generator_seed_determinism_unlabelled_challenge_not_forced_null(self):
        for family in ('tonic','drift','blocks','single_channel','colored_challenge'):
            item=dict(family=family,seed=31991,units=20,duration_s=200.1)
            a,truth,_=null_contesto.generate(item);b,_,_=null_contesto.generate(item)
            self.assertTrue(np.array_equal(a,b))
            self.assertIsNone(truth) if family=='colored_challenge' else self.assertEqual(truth,[])

    def test_protocol_freezes_disjoint_sets(self):
        s=rc.read(Path(__file__).parent/'PROTOCOLLO.json')
        self.assertEqual(len(s['tasks']),165);self.assertEqual(len(s['calibration_tasks']),48)
        seeds={}
        for item in s['tasks']+s['calibration_tasks']:
            if item.get('evaluation_set')=='development_existing':continue
            self.assertNotIn(item['seed'],seeds);seeds[item['seed']]=item['task']
        self.assertEqual(len(seeds),115)
        self.assertEqual(sum(t['evaluation_set']=='validation_new' for t in s['tasks']),64)

    def test_reference_cannot_hide_same_count_wrong_peak(self):
        d=dict(v42=dict(events=[proposal()]))
        r=dict(v42=[proposal(99.95)])
        self.assertFalse(rc.compare_native_events(d,r)['v42_native']['ok'])

    def test_bad_matrix_or_cutoff_rejected(self):
        for x in (np.ones(2001),np.full((2,2001),np.nan),np.full((2,2001),-1),np.ones((2,2))):
            with self.assertRaises(ValueError):dc.inspect(x,200.1)
        r=self.inspect(np.zeros((2,2001)))
        with self.assertRaises(ValueError):dc.apply(r,dict(kappa=float('nan')))

if __name__=='__main__':unittest.main()
