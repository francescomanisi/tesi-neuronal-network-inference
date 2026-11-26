"""Test locali dell'ablazione (senza sbi, torch, brian2)."""
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

import contratto5 as c5
import feature_contract as fc
import report5
import stage5


def fake_table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    data = {name: rng.uniform(0.1, 1.0, n) for name in fc.THETA_NAMES}
    data.update({'burst_interval_mean': rng.uniform(1, 20, n), 'burst_interval_cv': rng.uniform(.01, 1, n),
                 'burst_width_mean': rng.uniform(.1, 2, n), 'burst_offset_time_mean': rng.uniform(.05, 1, n),
                 'burst_mean_fr_mean': rng.uniform(.1, .9, n), 'burst_numsubpeaks_mean': rng.uniform(0, 3, n),
                 'burst_peak_fr_mean': rng.uniform(5, 300, n),
                 'params_settings.batch_seed': np.arange(n), 'params_settings.random_seed': np.arange(n),
                 'params_settings.sim_time': np.full(n, 200.1), 'params_analysis.early_stopped': ['False'] * n,
                 'burst_num': np.full(n, 5)})
    frame = pd.DataFrame(data)
    frame.loc[0, 'burst_peak_fr_mean'] = np.nan        # solo altezza invalida
    frame.loc[1, 'params_analysis.early_stopped'] = 'True'
    frame.loc[2, 'burst_num'] = 2
    return frame


class Contract(unittest.TestCase):
    def test_arms(self):
        self.assertEqual(c5.ARMS['nsf5'][:4], c5.ARMS['nsf4'])
        self.assertEqual(c5.ARMS['nsf5'][-1], 'burst_peak_fr_mean')
        z = fc.transform(np.array([[10., .5, .3, .2, 100.]]), c5.FEATURES_5)
        self.assertAlmostEqual(z[0, -1], 2.0)


class Stage(unittest.TestCase):
    def test_stage_same_rows_and_census(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); frame = fake_table()
            buf = io.StringIO(); frame.to_csv(buf, index=False)
            with zipfile.ZipFile(d / 't.zip', 'w') as z:
                z.writestr('training/x.csv', buf.getvalue())
            rep = stage5.stage(d / 't.zip', 'training/x.csv', d / 'staged')
            c = rep['counts']
            self.assertEqual(c['rows_total'], 400)
            self.assertEqual(c['height_invalid_only'], 1)
            self.assertEqual(c['rows_accepted'], 400 - 3)
            self.assertEqual(sum(s['rows'] for s in rep['splits'].values()), 397)
            with np.load(d / 'staged/train.npz') as tr:
                self.assertEqual(tr['features'].shape[1], 5)
                self.assertTrue((tr['features'][:, -1] > 0).all())


class Report(unittest.TestCase):
    def test_distances(self):
        real = {n: 1.0 for n in c5.FEATURES_5}
        sim = dict(real, burst_peak_fr_mean=100.0)
        self.assertEqual(report5.distance(sim, real, c5.FEATURES_4), 0.0)
        self.assertAlmostEqual(report5.distance(sim, real, c5.FEATURES_5), 2.0)
        self.assertIsNone(report5.distance(dict(sim, burst_interval_cv=0.0), real, c5.FEATURES_4))

    def test_collect_ranking(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d); target = {'id': 't', 'label': 'T', 'start_s': 0, 'duration_s': 200.1}
            folder = out / 'targets/t/arms/nsf5'
            (folder / 'target').mkdir(parents=True)
            cols = c5.FEATURES_5
            pd.DataFrame([{n: 1.0 for n in cols}]).to_csv(folder / 'target/author_all_features.csv', index=False)
            plan = []
            for i, scale in enumerate((3.0, 1.5, 1.0)):
                task = 'circuito%02d_seme1' % (i + 1)
                tf = folder / 'tasks' / task; tf.mkdir(parents=True)
                (tf / 'status.json').write_text(json.dumps({'state': 'analyzed'}))
                (tf / 'identity_report.json').write_text(json.dumps({'ok': True}))
                pd.DataFrame([{n: scale for n in cols}]).to_csv(tf / 'author_all_features.csv', index=False)
                plan.append({'task': task, 'sample_row': i, 'random_seed': 1, 'batch_seed': 2})
            (folder / 'plan.json').write_text(json.dumps(plan))
            rows, valid, real = report5.collect(out, target, 'nsf5')
            self.assertEqual([r['candidate'] for r in valid], [3, 2, 1])
            self.assertAlmostEqual(valid[1]['height_ratio_sim_over_real'], 1.5)


if __name__ == '__main__':
    unittest.main()
