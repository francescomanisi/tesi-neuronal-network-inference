import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import experiment as e


def row(v,draw=0,repeat=0):
    return dict(features=list(v),draw=draw,repeat=repeat)


class MultiseedContracts(unittest.TestCase):
    def test_budget_is_1377_without_training(self):
        op=e.options()
        self.assertEqual((op['targets']+1)*(1+op['oracle']+2*op['draws']*op['repeats']),1377)
        for kwargs in [dict(draws=1),dict(repeats=1),dict(targets=0),dict(oracle=0),dict(targets=True)]:
            with self.assertRaises(ValueError):e.options(**kwargs)

    def test_seed_stream_unique_and_excludes_training(self):
        blocked=[90_000_000,90_000_002,90_000_009,600022]
        seeds=list(itertools.islice(e.seed_stream(blocked),2000))
        self.assertEqual(len(set(seeds)),2000)
        self.assertFalse(set(seeds)&set(blocked))
        self.assertTrue(all(0<=x<2**31 for x in seeds))

    def test_targets_include_absent_bursts_without_fit_selection(self):
        d=dict(split=np.array(['train','test','validation','test','test']),theta=np.ones((5,4)),seed=np.arange(5),features=np.zeros((5,18)))
        c=dict(free={str(j):[] for j in range(4)})
        with patch.object(e,'base_params',return_value={str(j):1 for j in range(4)}):
            tt=e.make_targets(c,d,e.options(targets=2))
        self.assertEqual([t['dataset_id'] for t in tt],[1,3,None])
        self.assertEqual(tt[-1]['kind'],'reference')
        self.assertEqual(tt[0]['expected_features'][3],0)

    def test_cv_zero_available_differs_from_missing(self):
        a=np.zeros(18);b=a.copy();b[16]=1
        r=e.available_summary([row(a),row(b)],7)
        self.assertEqual(r['n_available'],1)
        self.assertEqual(r['q05_q50_q95'],[0.,0.,0.])
        self.assertIsNone(e.available_summary([row(a)],7)['q05_q50_q95'])

    def test_missing_shape_not_reported_as_zero_duration(self):
        a=np.zeros(18)
        self.assertIsNone(e.available_summary([row(a)],8)['q05_q50_q95'])
        self.assertEqual(e.available_summary([row(a)],3)['q05_q50_q95'],[0.,0.,0.])

    def test_nested_variance_keeps_unresolved_negative_component(self):
        rr=[]
        for draw in range(3):
            for rep,value in enumerate([1.,3.]):
                v=np.zeros(18);v[3]=value;rr.append(row(v,draw,rep))
        s=e.variance_parts(rr,3)
        self.assertGreater(s['within'],0)
        self.assertLess(s['between_corrected'],0)
        self.assertTrue(s['negative_component_unresolved'])

    def test_cv_variance_requires_complete_available_groups(self):
        rr=[]
        for draw in range(3):
            for rep in range(2):
                v=np.zeros(18);v[7]=.4+draw;v[16]=0 if draw==1 and rep==0 else 1
                rr.append(row(v,draw,rep))
        s=e.variance_parts(rr,7)
        self.assertEqual(s['n_groups'],2)

    def test_reference_excluded_from_aggregate(self):
        tt=[dict(key='test',kind='heldout',observed_features=[0.]*18),dict(key='reference',kind='reference',observed_features=[0.]*18)]
        rr=[]
        for t in tt:
            for arm,dist in [('oracle',1),('posterior',2),('prior',3)]:
                for draw in range(2):
                    for rep in range(2):rr.append(dict(target=t['key'],arm=arm,features=[0.]*18,draw=draw,repeat=rep,distance=dist if t['kind']=='heldout' else 100-dist))
        s=e.summarize(tt,rr,{})['aggregate_heldout']
        self.assertEqual(s['n_targets'],1)
        self.assertEqual(s['mean_posterior_minus_prior'],-1.)

    def test_os_lock_cannot_be_taken_twice_and_releases(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path=Path(folder)/'lock'
            with e.lock(path):
                with self.assertRaises(RuntimeError):
                    with e.lock(path):pass
            with e.lock(path):pass

    def test_concurrent_run_does_not_overwrite_status(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            p=Path(folder);(p/'STATUS.txt').write_text('running first job')
            with e.lock(p/'execution.lock'):
                with self.assertRaises(e.AlreadyRunningError):e.execute(p/'no-input',p,1)
            self.assertEqual((p/'STATUS.txt').read_text(),'running first job')

    def test_freeze_checks_addon_and_snapshots_input_before_execution(self):
        import freeze
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            p=Path(folder);pkg=p/'package';pkg.mkdir();src=p/'source';src.mkdir()
            (src/'STATUS.txt').write_text('complete')
            for name in ['data/dataset.npz','data/manifest.json','model/posterior.pt','model/training.json']:
                q=src/name;q.parent.mkdir(exist_ok=True);q.write_bytes(b'original')
            (pkg/'addon.py').write_text('original addon')
            (pkg/'MANIFEST_SHA256.json').write_text(json.dumps(dict(files={'addon.py':e.digest(pkg/'addon.py')})))
            (pkg/'addon.py').write_text('tampered addon')
            with patch.object(freeze,'ROOT',pkg):
                with self.assertRaisesRegex(ValueError,'Package file'):freeze.freeze(src,pkg/'runs/one',{})
                self.assertFalse((pkg/'runs/one').exists())
                (pkg/'addon.py').write_text('original addon')
                freeze.freeze(src,pkg/'runs/one',{})
            (src/'model/posterior.pt').write_bytes(b'later change')
            self.assertEqual((pkg/'runs/one/inputs/posterior.pt').read_bytes(),b'original')

    def test_engine_source_is_exact_original_manifest(self):
        m=json.loads((ROOT/'engine/MANIFEST_SHA256.json').read_text())['files']
        for name,h in m.items():self.assertEqual(e.digest(ROOT/'engine'/name),h,name)

    def test_modified_input_rejected_before_weights_loading(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            p=Path(folder);(p/'a').write_text('before')
            (p/'INPUT_MANIFEST.json').write_text(json.dumps(dict(files={'a':e.digest(p/'a')})))
            (p/'a').write_text('after')
            with self.assertRaisesRegex(ValueError,'Input changed'):e.inputs(p)

    def test_input_path_escape_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            p=Path(folder);(p/'INPUT_MANIFEST.json').write_text(json.dumps(dict(files={'../escape':'not-a-hash'})))
            with self.assertRaisesRegex(ValueError,'Input changed'):e.inputs(p)


if __name__=='__main__':unittest.main()
