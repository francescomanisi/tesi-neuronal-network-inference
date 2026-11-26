import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from unittest.mock import patch
import simulate_ppc

class Delivery(unittest.TestCase):
    def test_partial_and_nonfinite_record_can_be_saved(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'analysis.json'
            simulate_ppc._json(p, {'quality': {'x': float('nan'), 'y': [float('inf'), 2]}})
            self.assertEqual(json.loads(p.read_text())['quality'], {'x': None, 'y': [None, 2]})

    def test_profiles_saved_even_when_qc_insufficient(self):
        with tempfile.TemporaryDirectory() as d:
            import quality_core
            profiles = {'normalized_median': np.zeros(4001)}
            with patch.object(quality_core, 'analyze', return_value=(
                    {'state': 'qc_insufficient_epochs'}, [], profiles, [], [])):
                result = simulate_ppc.morphology_diagnostics(
                    {'pop_rates': {'t_ds': []}, 'summary_burst_stats': {}}, 'test', folder=Path(d))
            self.assertTrue((Path(d) / 'quality_profiles.npz').exists())
            self.assertEqual(result['comparison']['state'], 'candidate_not_qc_comparable')

if __name__ == '__main__':
    unittest.main()
