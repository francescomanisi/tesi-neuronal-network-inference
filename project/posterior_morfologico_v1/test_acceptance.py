import unittest
import numpy as np
from sbi_adapter import fixed_split_indices
from train_posterior import support_diagnostics

class AcceptanceTests(unittest.TestCase):
    def test_declared_split_uses_every_row_without_overlap(self):
        train, val = fixed_split_indices(70, 15)
        self.assertEqual(train.tolist(), list(range(70)))
        self.assertEqual(val.tolist(), list(range(70,85)))
        self.assertFalse(set(train) & set(val))
        with self.assertRaises(ValueError):
            fixed_split_indices(0,15)

    def test_nearest_neighbour_excludes_each_own_row(self):
        x=np.array([[0.],[2.],[5.]])
        result=support_diagnostics(x,np.array([[1.]]),['feature'],reference_rows=3)
        self.assertEqual(result['train_self_nearest_neighbour']['median'],2.)
        self.assertEqual(result['train_self_nearest_neighbour']['max'],3.)
        self.assertEqual(result['outside_nearest_neighbour']['median'],1.)

if __name__=='__main__':
    unittest.main()
