"""Regressione: il target usa l'ordine di import AutoMIND gia' riuscito."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import target_recompute  # noqa: E402


class TestTargetImportOrder(unittest.TestCase):
    def test_official_modules_load_before_hash_verification(self):
        calls = []
        module = object()

        def load():
            calls.append("load")
            return module, object()

        def verify(base, ledger, loaded_module):
            calls.append("verify")
            self.assertIs(loaded_module, module)
            raise target_recompute.TargetError("stop before target inputs")

        with tempfile.TemporaryDirectory() as folder:
            with patch.object(target_recompute, "load_official_modules", side_effect=load), \
                 patch.object(target_recompute, "verify_analysis_module", side_effect=verify):
                with self.assertRaisesRegex(target_recompute.TargetError,
                                            "stop before target inputs"):
                    target_recompute.recompute(Path(folder), Path(folder) / "out")
        self.assertEqual(calls, ["load", "verify"])

    def test_loaded_module_must_match_successful_benchmark_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "analysis_utils.py"
            source.write_text("# exact source\n", encoding="utf-8")
            environment = base / target_recompute.BENCH / "provenance" / "environment.json"
            environment.parent.mkdir(parents=True)
            expected = target_recompute.sha256(source)
            environment.write_text(json.dumps({"modules": {
                "automind.utils.analysis_utils": {"sha256": expected}}}), encoding="utf-8")
            ledger = {}
            module = SimpleNamespace(__file__=str(source))
            result = target_recompute.verify_analysis_module(base, ledger, module)
            self.assertTrue(result["matches_benchmark"])
            self.assertEqual(ledger[str(source.resolve())], expected)
            source.write_text("# changed source\n", encoding="utf-8")
            with self.assertRaises(target_recompute.TargetError):
                target_recompute.verify_analysis_module(base, {}, module)


if __name__ == "__main__":
    unittest.main()
