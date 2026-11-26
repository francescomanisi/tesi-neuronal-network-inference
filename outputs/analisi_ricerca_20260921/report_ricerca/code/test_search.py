import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import search_protocol as p
import collect_search as c
import search_circuits as search


def row(cid, arm="ordinary", timing=1, height=1, shape=1, state="evaluated"):
    return {"candidate_id":cid,"arm":arm,"eligible":True,"state":state,
            "timing_score":timing,"height_score":height,"shape_score":shape,
            "augmented_score":(timing+height+shape)/3}


class SearchTests(unittest.TestCase):
    def test_exact_match_zero_scores(self):
        self.assertTrue(all(v==0 for v in p.scores([1,2,3,4],100,0,[1,2,3,4],100).values()))

    def test_declared_scales_and_equal_blocks(self):
        result=p.scores([1.25]*4,125,.1,[1]*4,100)
        for value in result.values(): self.assertAlmostEqual(value,1)

    def test_shape_penalty_not_percent(self):
        result=p.scores([1,2,3,4],100,.347,[1,2,3,4],100)
        self.assertAlmostEqual(result['shape_score'],3.47)
        self.assertEqual(result['height_score'],0)

    def test_log_scales_symmetric_for_inverse_ratios(self):
        a=p.scores([1.25]*4,125,.1,[1]*4,100)
        b=p.scores([.8]*4,80,.1,[1]*4,100)
        self.assertAlmostEqual(a['augmented_score'],b['augmented_score'])

    def test_invalid_inputs_never_ranked(self):
        for v in ([0,1,1,1],[np.nan,1,1,1]):
            with self.assertRaises(ValueError): p.scores(v,100,.1,[1]*4,100)
        self.assertFalse(p.eligible(row('bad',state='early_stopped')))
        self.assertFalse(p.eligible(row('bad',shape=np.nan)))

    def test_three_peaks_required_and_common_window(self):
        bursts={'burst_times':np.array([1.,20.,30.,50.,210.]),'burst_widths':np.array([5.,2.,2.,2.,5.]),
                'burst_width_ips':np.array([[0,2],[19,21],[29,31],[49,51],[209,211]])}
        values=p.timing_features(bursts)
        np.testing.assert_allclose(values,[15,1/3,2,1])
        bursts['burst_times']=np.array([1.,2.,30.,50.,210.])
        self.assertIsNone(p.timing_features(bursts))

    def test_constant_intervals_unusable_for_log_cv(self):
        bursts={'burst_times':np.array([20.,30.,40.]),'burst_widths':np.ones(3),
                'burst_width_ips':np.array([[19,21],[29,31],[39,41]])}
        self.assertIsNone(p.timing_features(bursts))

    def test_selection_keeps_timing_control_and_augmented_winners(self):
        rows=[row('a',timing=.1,height=10,shape=10),row('b',timing=1,height=.1,shape=.1),
              row('c',timing=2,height=.2,shape=.2),row('d',timing=3,height=3,shape=3),row('e',timing=0,height=0,shape=0,state='early_stopped')]
        selected=p.select(rows)
        self.assertEqual({r['candidate_id'] for r in selected},{'a','b','c'})
        self.assertEqual(next(r for r in selected if r['candidate_id']=='a')['selected_by'],['timing_score'])

    def test_selection_deduplicates_and_respects_two_arms(self):
        rows=[row('a'),row('b',timing=2),row('c',arm='high_density'),row('d',arm='high_density',timing=2)]
        chosen=p.select(rows)
        self.assertEqual(len(chosen),4)
        self.assertEqual(next(x for x in chosen if x['candidate_id']=='a')['selected_by'],['timing_score','augmented_score'])
        self.assertEqual(p.select([]),[])

    def test_pareto_retains_tradeoffs(self):
        rows=[row('a',timing=1,height=2,shape=1),row('b',timing=2,height=1,shape=1),row('dominated',timing=3,height=3,shape=3)]
        self.assertEqual(set(p.pareto_ids(rows)),{'a','b'})

    def test_validation_does_not_hide_failures(self):
        a=row('a');a.update(source_candidate_id='selected')
        b=row('b',state='early_stopped');b.update(source_candidate_id='selected',eligible=False)
        c_=row('c',state='simulation_error');c_.update(source_candidate_id='selected',eligible=False)
        result=c.validation_groups([a,b,c_])[0]
        self.assertEqual((result['runs'],result['evaluable']),(3,1))
        self.assertEqual(result['augmented_score_median'],1)

    def test_partial_report_archive_contains_no_raw_pickle(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            f=root/'discovery'/'ordinary_001';f.mkdir(parents=True)
            (f/'status.json').write_text(json.dumps({'candidate_id':'ordinary_001','arm':'ordinary','state':'queued','eligible':False}))
            (f/'simulation_raw.pickle').write_bytes(b'not included')
            c.collect(root)
            with tarfile.open(root/'report_ricerca_da_condividere.tar.gz') as ar:
                names=ar.getnames()
                self.assertTrue(any(n.endswith('REPORT.md') for n in names))
                self.assertFalse(any(n.endswith('.pickle') for n in names))

    def test_budget_and_seed_separation(self):
        self.assertEqual(p.N_PER_ARM*len(p.ARMS),100)
        self.assertEqual(len(p.DISCOVERY_SEEDS),50)
        self.assertFalse(set(p.DISCOVERY_SEEDS)&set(p.VALIDATION_SEEDS))
        self.assertEqual(100+(2*3+1)*len(p.VALIDATION_SEEDS),121)

    def test_early_stop_excluded_before_analysis(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            (folder/'status.json').write_text(json.dumps({'state':'simulated','candidate_id':'a','early_stopped':True,'actual_sim_time_s':10.1}))
            with patch.object(search.b,'simulate_one',return_value=('a','simulated')), patch.object(search,'evaluate_raw') as analyze:
                cid,state=search.run_one(('a',str(folder),'unused'))
                self.assertEqual(state,'early_stopped')
                analyze.assert_not_called()
            self.assertFalse(json.loads((folder/'status.json').read_text())['eligible'])

    def test_repeated_simulator_failure_not_reclassified_as_no_bursts(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            (folder/'status.json').write_text(json.dumps({'state':'simulation_error','candidate_id':'a','eligible':False}))
            with patch.object(search.b,'simulate_one',return_value=('a','simulation_error')), patch.object(search,'evaluate_raw') as analyze:
                _,state=search.run_one(('a',str(folder),'unused'))
                self.assertEqual(state,'simulation_error')
                analyze.assert_not_called()


if __name__=='__main__':
    unittest.main(verbosity=2)
