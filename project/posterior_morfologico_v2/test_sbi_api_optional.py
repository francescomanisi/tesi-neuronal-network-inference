"""Test opzionale dell'API sbi reale.

In locale torch/sbi non sono installati: il test verifica che l'assenza sia
segnalata in modo esplicito e non venga mascherabile come "addestrato".
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sbi_adapter  # noqa: E402
import selftest_sbi  # noqa: E402


class TestSbiApi(unittest.TestCase):
    def test_absence_or_real_api_is_explicit(self):
        environment = sbi_adapter.environment_report()
        self.assertIn("packages", environment)
        try:
            modules = sbi_adapter.require_sbi()
        except sbi_adapter.SbiUnavailable as exc:
            self.assertIn("sbi/torch non disponibili", str(exc))
            self.assertEqual(environment["packages"]["sbi"], "non installato")
            self.skipTest("sbi/torch assenti localmente: dipendenza HPC dichiarata, "
                          "nessun posterior reale addestrato qui.")
        self.assertTrue(hasattr(modules["SNPE"], "__init__"))
        import inspect
        signature = inspect.signature(modules["SNPE"].__init__)
        self.assertIn("prior", signature.parameters)

    def test_environment_report_lists_expected_packages(self):
        report = sbi_adapter.environment_report()
        for package in ("numpy", "pandas", "torch", "sbi"):
            self.assertIn(package, report["packages"])

    def test_selftest_fails_explicitly_without_sbi(self):
        """Il selftest reale non deve mai passare per finto dove sbi manca."""
        try:
            modules = sbi_adapter.require_sbi()
        except sbi_adapter.SbiUnavailable:
            import tempfile
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(sbi_adapter.SbiUnavailable) as context:
                    selftest_sbi.run_selftest(folder, "nonexistent.pickle", "0" * 64)
                self.assertIn("sbi/torch non disponibili", str(context.exception))
                self.assertFalse((__import__("pathlib").Path(folder) / "selftest_report.json")
                                 .exists())
            self.skipTest("sbi/torch assenti: smoke test reale rimandato al job HPC, "
                          "dichiarato come dipendenza non verificata localmente.")
        self.assertTrue(hasattr(modules["SNPE"], "__init__"))


if __name__ == "__main__":
    unittest.main()
