"""Test del controllo prior: hash, ordine, supporto, confronto con il contratto."""
import json
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc  # noqa: E402
import prior_guard  # noqa: E402

PACKAGE = Path(__file__).parent


class FakeUniform:
    def __init__(self, low, high):
        self.low = float(low)
        self.high = float(high)

    def __repr__(self):
        return "Uniform(low: %r, high: %r)" % (self.low, self.high)


class FakeUnbounded:
    """Marginale senza limiti: il supporto non e limitato, va rifiutata."""

    def __repr__(self):
        return "Normal(loc: 0, scale: 1)"


class FakePrior:
    def __init__(self, names, marginals, units=None):
        self.names = list(names)
        self.marginals = list(marginals)
        self.b2_units = list(units or ["1.0"] * len(names))
        self.as_dict = {name: {"unit": "1.0", "marginal": marginal}
                        for name, marginal in zip(self.names, self.marginals)}


def contract_prior():
    contract = json.loads((PACKAGE / "PRIOR_CONTRACT.json").read_text(encoding="utf-8"))
    names, bounds = prior_guard.parse_contract(contract)
    return FakePrior(names, [FakeUniform(*bounds[name]) for name in names])


class TestPriorGuard(unittest.TestCase):
    def test_contract_parsing_and_match(self):
        contract = json.loads((PACKAGE / "PRIOR_CONTRACT.json").read_text(encoding="utf-8"))
        names, bounds = prior_guard.parse_contract(contract)
        self.assertEqual(names, fc.THETA_NAMES)
        self.assertEqual(len(bounds), 28)
        prior = contract_prior()
        report = prior_guard.compare_with_contract(prior, contract)
        self.assertTrue(report["matches_contract"])
        self.assertEqual(report["n_differences"], 0)
        validation = prior_guard.validate_prior(prior)
        self.assertEqual(validation["n_supported"], 28)
        matrix = validation["minmax"]
        self.assertTrue((matrix[:, 1] > matrix[:, 0]).all())

    def test_wrong_order_is_rejected(self):
        prior = contract_prior()
        prior.names = list(reversed(prior.names))
        with self.assertRaises(prior_guard.UnsupportedPriorError):
            prior_guard.validate_prior(prior)

    def test_unbounded_marginal_is_rejected(self):
        prior = contract_prior()
        prior.marginals[7] = FakeUnbounded()
        with self.assertRaises(prior_guard.UnsupportedPriorError) as context:
            prior_guard.validate_prior(prior)
        self.assertIn("low", str(context.exception))

    def test_difference_from_contract_is_reported_not_hidden(self):
        contract = json.loads((PACKAGE / "PRIOR_CONTRACT.json").read_text(encoding="utf-8"))
        prior = contract_prior()
        prior.marginals[0].high += 0.5
        report = prior_guard.compare_with_contract(prior, contract)
        self.assertFalse(report["matches_contract"])
        self.assertEqual(report["n_differences"], 1)
        self.assertEqual(report["differences"][0]["name"], fc.THETA_NAMES[0])

    def test_log_prob_is_required_without_uniform_fallback(self):
        """Un prior senza log_prob e un errore: nessun ripiego uniforme."""
        prior = contract_prior()
        self.assertFalse(hasattr(prior, "log_prob"))
        with self.assertRaises(prior_guard.PriorError) as context:
            prior_guard.prior_log_prob(prior, np.zeros((1, 28)))
        self.assertIn("log_prob", str(context.exception))

    def test_support_check_counts_rows_outside(self):
        prior = contract_prior()
        low = np.array([m.low for m in prior.marginals])
        high = np.array([m.high for m in prior.marginals])
        inside = ((low + high) / 2)[None, :]
        outside = inside.copy()
        outside[0, 0] = high[0] + 1.0
        report = prior_guard.check_support(prior, np.vstack([inside, outside]))
        self.assertEqual(report["n_rows"], 2)
        self.assertEqual(report["n_outside"], 1)
        self.assertFalse(report["all_inside"])
        self.assertEqual(report["outside_rows"], [1])
        self.assertEqual(prior_guard.check_support(prior, inside)["all_inside"], True)
        with self.assertRaises(prior_guard.UnsupportedPriorError):
            broken = contract_prior()
            broken.marginals[3] = FakeUnbounded()
            prior_guard.check_support(broken, inside)
        nan_rows = inside.copy()
        nan_rows[0, 5] = np.nan
        report = prior_guard.check_support(prior, nan_rows)
        self.assertEqual(report["n_outside"], 1)
        self.assertFalse(report["all_inside"])

    def test_hash_checked_before_unpickling(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prior.pickle"
            path.write_bytes(pickle.dumps(contract_prior()))
            digest = prior_guard.sha256(path)
            prior, observed, matched = prior_guard.load_prior(path, digest)
            self.assertTrue(matched)
            self.assertEqual(observed, digest)
            self.assertEqual(len(prior.names), 28)
            with self.assertRaises(prior_guard.PriorError):
                prior_guard.load_prior(path, "0" * 64, require_match=True)
            # con require_match False il file viene letto ma la mancata corrispondenza
            # resta registrata come False, non promossa silenziosamente
            _, _, matched = prior_guard.load_prior(path, "0" * 64, require_match=False)
            self.assertFalse(matched)

    def test_hash_is_mandatory_in_the_real_path(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prior.pickle"
            path.write_bytes(pickle.dumps(contract_prior()))
            with self.assertRaises(prior_guard.PriorError) as context:
                prior_guard.load_prior(path, None, require_match=True)
            self.assertIn("obbligatorio", str(context.exception))

    def test_real_contract_matches_documented_bounds(self):
        """Il prior documentato ha i limiti del contratto: approvazione del default."""
        contract = json.loads((PACKAGE / "PRIOR_CONTRACT.json").read_text(encoding="utf-8"))
        prior = contract_prior()
        report = prior_guard.compare_with_contract(prior, contract)
        self.assertTrue(report["matches_contract"])
        self.assertEqual(report["marginal_types"], ["FakeUniform"])


if __name__ == "__main__":
    unittest.main()
