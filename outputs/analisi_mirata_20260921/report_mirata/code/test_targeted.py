import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import protocol as p
import search_targeted as s
import collect_report as c


def row(cid='x',score=1,seed=930001,source='x'):
    return {'candidate_id':cid,'arm':'local','source_candidate_id':source,'random_seed':seed,
            'state':'evaluated','eligible':True,**{k:score for k in p.OBJECTIVES+['balanced_score','morphology_score','height_score']},
            'normalized_profile_rmse':.1,'occupancy80_first_second_median':.2,'late_area_fraction_median':.3}


class ProtocolTests(unittest.TestCase):
    def test_reflection_large_steps(self):
        np.testing.assert_allclose(p.reflect(np.array([-4.2,-1.2,-.2,0,.7,1,1.2,2.2,8.2])),[.2,.8,.2,0,.7,1,.8,.2,.2])

    def test_local_reproducible_bounded_sparse(self):
        low=np.linspace(-80,1,28); high=low+np.linspace(1,20000,28); anchor=(low+high)/2
        x,info=p.local_draws(anchor,low,high,np.random.default_rng(123),90)
        y,_=p.local_draws(anchor,low,high,np.random.default_rng(123),90)
        np.testing.assert_array_equal(x,y)
        self.assertTrue(np.all(x>=low) and np.all(x<=high))
        self.assertEqual(len({(len(r['changed_coordinate_indices']),r['sigma_fraction_of_range']) for r in info}),9)
        for r,details in zip(x,info):
            self.assertEqual(np.count_nonzero(r!=anchor),len(details['changed_coordinate_indices']))

    def test_local_near_boundary(self):
        for anchor in [np.zeros(28),np.ones(28)]:
            x,_=p.local_draws(anchor,np.zeros(28),np.ones(28),np.random.default_rng(4))
            self.assertTrue(np.all((x>=0)&(x<=1)))

    def test_reject_invalid_center(self):
        with self.assertRaises(ValueError): p.local_draws(np.full(28,2.),np.zeros(28),np.ones(28),np.random.default_rng(1))

    def test_zero_cv_is_valid(self):
        times=np.array([10.,20.,30.])
        features=p.timing_features({'burst_times':times,'burst_widths':np.ones(3),'burst_width_ips':np.column_stack([times-.5,times+.5])})
        self.assertEqual(features[1],0)
        self.assertIsNone(p.timing_features({'burst_times':[10.,20.]}))

    def test_target_scores_zero_and_tradeoff(self):
        summary={'normalized_profile_rmse':0.,'peak_rate_median':100.,'occupancy80_first_second_median':.114,'late_area_fraction_median':.4386}
        target={'timing':[25.,.2,1.5,1.4],'summary':summary}
        scores=p.scores(target['timing'],summary,target)
        self.assertTrue(all(v==0 for v in scores.values()))
        changed={**summary,'late_area_fraction_median':0.,'occupancy80_first_second_median':.114}
        scores=p.scores([25.,0.,1.5,1.4],changed,target)
        self.assertGreater(scores['tail_score'],4)
        self.assertEqual(scores['shape_score'],0)
        self.assertGreater(scores['timing_score'],0)

    def test_selection_budget_and_exclusion(self):
        rows=[row(f'c{i}',i+1) for i in range(20)]
        bad=row('bad',0); bad['eligible']=False
        nan=row('nan',0); nan['shape_score']=float('nan')
        selected=p.select(rows+[bad,nan])
        self.assertLessEqual(len(selected),6)
        self.assertEqual([r['candidate_id'] for r in selected],['c0','c1'])
        self.assertEqual(p.select([]),[])
        self.assertEqual(p.pareto_ids(rows+[bad,nan]),['c0'])

    def test_pareto_tradeoff(self):
        a,b=row('a'),row('b'); a['timing_score']=0; b['shape_score']=0
        self.assertEqual(p.pareto_ids([a,b,row('c',2)]),['a','b'])

    def test_validation_seeds_disjoint_and_budget(self):
        self.assertEqual(len(p.ANCHORS)*p.N_LOCAL+p.N_GLOBAL,200)
        self.assertEqual(200+(6+len(p.ANCHORS))*len(p.VALIDATION_SEEDS),227)
        self.assertFalse(set(p.VALIDATION_SEEDS)&set(range(510001,510201)))
        self.assertFalse(set(p.VALIDATION_SEEDS)&set(range(910001,910004)))
        self.assertFalse(set(p.VALIDATION_SEEDS)&set(range(920001,920004)))


class ExecutionTests(unittest.TestCase):
    def test_early_stop_never_evaluated(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); s.b.save_json(folder/'status.json',{'state':'simulated','early_stopped':True,'actual_sim_time_s':10.1})
            with patch.object(s.b,'simulate_one'),patch.object(s,'analyze_case') as analyze:
                _,state=s.run_one(('x',tmp,str(folder/'missing_target.pickle')))
            self.assertEqual(state,'early_stopped'); analyze.assert_not_called()
            self.assertFalse(c.read(folder/'status.json')['eligible'])

    def test_error_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); s.b.save_json(folder/'status.json',{'state':'simulator_empty_return','reason':'original error'})
            with patch.object(s.b,'simulate_one'),patch.object(s,'analyze_case') as analyze:
                _,state=s.run_one(('x',tmp,'unused'))
            self.assertEqual(state,'simulator_empty_return'); analyze.assert_not_called()
            self.assertEqual(c.read(folder/'status.json')['reason'],'original error')

    def test_analysis_error_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); s.b.save_json(folder/'status.json',{'state':'simulated','actual_sim_time_s':200.1})
            with patch.object(s.b,'simulate_one'),patch.object(s.b,'load_pickle',side_effect=ValueError('test missing input')):
                _,state=s.run_one(('x',tmp,'missing'))
            self.assertEqual(state,'analysis_error')
            self.assertIn('test missing input',c.read(folder/'status.json')['error'])

    def test_completed_worker_status_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); s.b.save_json(folder/'status.json',{'state':'simulated','actual_sim_time_s':200.1,'candidate_id':'x','arm':'local'})
            metrics={**row(),'analysis_state':'evaluated','qc_state':'qc_comparable'}
            with patch.object(s.b,'simulate_one'),patch.object(s.b,'load_pickle',side_effect=[{'params':{}},({}, {})]),patch.object(s,'analyze_case',return_value=(metrics,{},[1,0,1,1])):
                _,state=s.run_one(('x',tmp,'unused'))
            self.assertEqual(state,'evaluated')
            self.assertTrue(p.eligible(c.read(folder/'status.json')))


class ReportTests(unittest.TestCase):
    def test_failed_seeds_not_hidden(self):
        a=row(); b=row('x2',source='x',seed=930002); b.update(state='early_stopped',eligible=False)
        summary=c.summarize_validation([a,b])[0]
        self.assertEqual(summary['evaluable'],1)
        self.assertEqual(summary['attempted'],2)
        self.assertEqual(summary['expected_seeds'],3)
        self.assertEqual(summary['balanced_score_n'],1)

    def test_pairs_do_not_impute_missing(self):
        a=row(score=.5); control=row('control',score=1,source=p.ANCHORS[0])
        pairs=c.paired_comparisons([a,control])
        good=[r for r in pairs if r['paired_evaluable']]
        self.assertEqual(len(good),1)
        self.assertTrue(good[0]['all_four_no_worse'])
        self.assertTrue(good[0]['at_least_one_better'])
        self.assertTrue(any(not r['paired_evaluable'] and 'balanced_score_difference' not in r for r in pairs))

    def test_partial_archive_excludes_spikes_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp); case=run/'discovery/x'; case.mkdir(parents=True)
            s.b.save_json(case/'status.json',row())
            (case/'simulation_raw.pickle').write_bytes(b'huge spikes')
            cache=case/'cython_cache'; cache.mkdir(); (cache/'noise.py').write_text('not included')
            archive=c.collect(run,make_plots=False)
            with tarfile.open(archive) as tar:
                names=tar.getnames()
                self.assertTrue(any(n.endswith('LEGGIMI_RISULTATI.md') for n in names))
                self.assertFalse(any(n.endswith('.pickle') or 'cython_cache' in n for n in names))
            self.assertIn('1/200', (run/'LEGGIMI_RISULTATI.md').read_text(encoding='utf-8'))


if __name__=='__main__': unittest.main()
