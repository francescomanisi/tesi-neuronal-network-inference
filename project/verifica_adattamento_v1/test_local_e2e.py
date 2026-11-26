"""E2E con simulatore FINTO e VERO process pool: screen -> select -> validazione.

La fixture crea i moduli `brian2`/`automind` finti in una cartella temporanea e li
espone ai sottoprocessi via `PYTHONPATH`: il pacchetto usa quindi il suo vero
`pool_runner` + `ppc_worker` (processi separati, timeout, log) e la sua vera
analisi. Solo il simulatore e' sintetico e il rapporto lo dichiara.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fixture_synthetic as fx
import run_locale

PACKAGE = Path(__file__).resolve().parent
# Una sola famiglia (centro + 2 dosi): con 7 semi per configurazione la fixture
# resta abbastanza veloce da girare come preflight del job.
DIMENSIONS = 1


def load_fake_modules(fake_dir):
    sys.path.insert(0, str(fake_dir))
    for name in [item for item in list(sys.modules)
                 if item.split(".")[0] in ("brian2", "automind")]:
        del sys.modules[name]
    import brian2
    from automind.utils import analysis_utils, data_utils
    import quality_core
    return {"compute": analysis_utils.compute_summary_features,
            "quality": quality_core.analyze, "data_utils": data_utils,
            "second_unit": brian2.second}


def build_case(tmp, dimensions=DIMENSIONS):
    tmp = Path(tmp)
    fx.build_reference_run(tmp / "reference")
    source = fx.build_source_plan(tmp / "source", tmp / "reference")
    multiseed = fx.build_multiseed_run(tmp / "multiseed", source["plan"])
    fake = fx.write_fake_modules(tmp / "fake")
    params = tmp / "params.pickle"
    params.write_bytes(pickle.dumps({"fixture": True}))
    center, _provenance = run_locale.sg.select_center(source["plan"])
    bounds = fx.fixture_oat_bounds(center["theta"], 0.01)
    configs = fx.reduced_configs(center["theta"], width=0.01,
                                 dimensions=dimensions)
    args = argparse.Namespace(
        run=tmp / "run", source_plan=source["path"],
        reference_run=tmp / "reference", multiseed_run=multiseed["root"],
        audit_run=None, code_dir=PACKAGE, prior=None, prior_sha256=None,
        params=params, workers=4, per_sim_walltime=300.0, time_budget_hours=0.5,
        skip_sims=False, resume=False, recover_stale_lock=False, synthetic=True,
        install_signals=False)
    env = {**os.environ, "PYTHONPATH": str(fake) + os.pathsep + str(PACKAGE),
           "MPLCONFIGDIR": str(tmp / "mpl"), "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "NUMEXPR_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    return {"tmp": tmp, "source": source, "multiseed": multiseed, "fake": fake,
            "params": params, "center": center, "bounds": bounds,
            "configs": configs, "args": args, "env": env}


class TestLocalEndToEnd(unittest.TestCase):
    def test_screening_selection_validation_figures_archive_and_resume(self):
        with tempfile.TemporaryDirectory() as name:
            case = build_case(name)
            modules = load_fake_modules(case["fake"])
            code = run_locale.execute(case["args"], modules=modules,
                                      bounds=case["bounds"], env=case["env"],
                                      configs_override=case["configs"])
            self.assertEqual(code, 0)
            run = case["args"].run
            status = json.loads((run / "run_status.json").read_text())
            self.assertEqual(status["state"], "finished")
            self.assertFalse(status["partial"])
            summary = json.loads((run / "locale_summary.json").read_text())
            self.assertEqual(summary["validation_state"]["state"], "validated")
            self.assertTrue(summary["selection"]["selected"])
            seed_check = json.loads((run / "screen_seed_propagation.json").read_text())
            self.assertTrue(seed_check["ok"])
            self.assertEqual(seed_check["checked"], 3 * 7)
            plan = json.loads((run / "plan.json").read_text())
            expected = len(plan["screening_tasks"]) + \
                len(json.loads((run / "validation_plan.json").read_text())["tasks"])
            metrics = [path for path in (run / "tasks").glob("*/metrics.json")
                       if not path.parent.name.startswith("_")]
            self.assertEqual(len(metrics), expected)
            for path in metrics:
                payload = json.loads(path.read_text())
                self.assertNotIn("plot", payload)
            validation = json.loads((run / "validation_summaries.json").read_text())
            self.assertEqual(len(validation["summaries"]),
                             1 + len(summary["selection"]["selected"]))
            figures = summary["figures"]
            self.assertEqual(figures["missing_mandatory"], [])
            self.assertEqual(figures["rendered"], len(figures["mandatory"]))
            self.assertGreaterEqual(len(figures["mandatory"]), 12)
            archive = run / run_locale.ARCHIVE_NAME
            self.assertTrue(archive.is_file())
            with tarfile.open(archive) as tar:
                names = tar.getnames()
            self.assertTrue(any(item.endswith("REPORT_ADATTAMENTO.md")
                                for item in names))
            self.assertFalse(any(item.endswith(".npz") for item in names))
            self.assertFalse(any(item.endswith(".pickle") for item in names))
            report = (run / "REPORT_ADATTAMENTO.md").read_text()
            self.assertIn("sensitivity", report)
            self.assertIn("ESPLORATIVA", report)
            before = {folder.name: (folder / "analysis.json").stat().st_mtime_ns
                      for folder in (run / "tasks").glob("*/")
                      if (folder / "analysis.json").is_file()}
            case["args"].resume = True
            code = run_locale.execute(case["args"], modules=modules,
                                      bounds=case["bounds"], env=case["env"],
                                      configs_override=case["configs"])
            self.assertEqual(code, 0)
            screen_pool = json.loads((run / "screen_pool_results.json").read_text())
            self.assertEqual(screen_pool["results"], [])
            after = {folder.name: (folder / "analysis.json").stat().st_mtime_ns
                     for folder in (run / "tasks").glob("*/")
                     if (folder / "analysis.json").is_file()}
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
