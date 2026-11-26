"""Prova end-to-end di training e campionamento su dati sintetici, eseguita nell'ambiente HPC
prima della parte scientifica (saltata dove sbi/torch o il prior non sono disponibili)."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import contratto5 as c5
import feature_contract as fc

SPEC = json.loads((Path(__file__).parent / 'PROTOCOLLO.json').read_text(encoding='utf-8'))
PRIOR = SPEC['inputs']['prior']
AVAILABLE = (importlib.util.find_spec('sbi') is not None and importlib.util.find_spec('torch') is not None
             and Path(PRIOR['path']).is_file())


@unittest.skipUnless(AVAILABLE, 'sbi/torch o prior non disponibili: prova riservata all HPC')
class TrainSampleSmoke(unittest.TestCase):
    def test_train_and_sample_both_arms(self):
        import prior_guard
        import trainer5
        import campiona5
        prior, _, _ = prior_guard.load_prior(PRIOR['path'], PRIOR['sha256'])
        mm = prior_guard.validate_prior(prior)['minmax']
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); staged = d / 'staged'; staged.mkdir()
            for name, n in (('train', 300), ('validation', 80), ('test', 80)):
                theta = mm[:, 0] + rng.uniform(.05, .95, (n, fc.THETA_DIM)) * (mm[:, 1] - mm[:, 0])
                feats = np.column_stack([rng.uniform(1, 20, n), rng.uniform(.05, 1, n), rng.uniform(.1, 2, n),
                                         rng.uniform(.05, 1, n), rng.uniform(5, 300, n)])
                np.savez_compressed(staged / (name + '.npz'), theta=theta, features=feats, row_id=np.arange(n))
            target = d / 'author_all_features.csv'
            pd.DataFrame([dict(zip(c5.FEATURES_5, (10., .3, .5, .3, 50.)))]).to_csv(target, index=False)
            for arm in ('nsf4', 'nsf5'):
                meta = trainer5.train(staged, d / arm, arm, PRIOR['path'], PRIOR['sha256'],
                                      {'max_epochs': 2, 'threads': 2, 'batch_size': 64})
                self.assertEqual(meta['n_features'], len(c5.ARMS[arm]))
                rec = campiona5.sample(d / arm, staged, target, d / (arm + '_s'), n_keep=5, oversample=4, seed=1, batch=200)
                self.assertEqual(rec['state'], 'sampled')
                frame = pd.read_csv(d / (arm + '_s') / 'samples_physical.csv')
                self.assertEqual(len(frame), 5)
                theta = frame[fc.THETA_NAMES].to_numpy(float)
                self.assertTrue(((theta >= mm[:, 0]) & (theta <= mm[:, 1])).all())
                self.assertTrue(np.all(np.diff(frame['infer.log_prob'].to_numpy()) <= 1e-9))


if __name__ == '__main__':
    unittest.main()
