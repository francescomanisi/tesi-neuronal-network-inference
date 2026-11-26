"""End-to-end con simulatore FINTO e VERO process pool: 33 task, resume, archivio.

La fixture crea i moduli `brian2`/`automind` finti in una cartella temporanea e
li espone ai sottoprocessi via `PYTHONPATH`: il pacchetto usa quindi il suo vero
`pool_runner` + `ppc_worker` (processi separati, timeout, log) e la sua vera
analisi. Solo il simulatore e' sintetico e il rapporto lo dichiara.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fixture_synthetic as fx
import run_multiseed

PACKAGE = Path(__file__).resolve().parent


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


def make_args(tmp, params):
    return argparse.Namespace(
        run=tmp / "run", source_plan=tmp / "source" / "plan.json",
        reference_run=tmp / "reference", audit_run=None, code_dir=PACKAGE,
        prior=None, prior_sha256=None, params=params, workers=4,
        per_sim_walltime=300.0, time_budget_hours=0.3, skip_sims=False,
        resume=False, recover_stale_lock=False, synthetic=True,
        install_signals=False)


class TestMultiseedEndToEnd(unittest.TestCase):
    def test_full_pipeline_resume_and_archive(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            fx.build_reference_run(tmp / "reference")
            fx.build_source_plan(tmp / "source", tmp / "reference")
            fake = fx.write_fake_modules(tmp / "fake")
            params = tmp / "params.pickle"
            params.write_bytes(pickle.dumps({"fixture": True}))
            modules = load_fake_modules(fake)
            env = {**os.environ, "PYTHONPATH": str(fake) + os.pathsep + str(PACKAGE),
                   "MPLCONFIGDIR": str(tmp / "mpl"), "OMP_NUM_THREADS": "1",
                   "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "NUMEXPR_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
            args = make_args(tmp, params)
            code = run_multiseed.execute(args, modules=modules,
                                         bounds=fx.fixture_bounds(), env=env)
            self.assertEqual(code, 0)
            status = json.loads((args.run / "run_status.json").read_text())
            self.assertEqual(status["state"], "finished")
            self.assertEqual(status["exit_code"], 0)
            self.assertFalse(status["partial"])
            plan = json.loads((args.run / "plan.json").read_text())
            self.assertEqual(plan["counts"]["total"], 33)
            task_dirs = sorted(folder for folder in (args.run / "tasks").glob("*/")
                               if not folder.name.startswith("_"))
            self.assertEqual(len(task_dirs), 33)
            for folder in task_dirs:
                self.assertTrue((folder / "analysis.json").is_file(), folder.name)
                self.assertTrue((folder / "rate_trace.npz").is_file(), folder.name)
                self.assertFalse((folder / "simulation_raw.pickle").exists())
                metrics = json.loads((folder / "metrics.json").read_text())
                self.assertNotIn("plot", metrics)
            self.assertEqual(len(list((args.run / "features").glob("*.json"))), 33)
            seed_check = json.loads((args.run / "seed_propagation.json").read_text())
            self.assertTrue(seed_check["ok"])
            self.assertEqual(seed_check["checked"], 33)
            summary = json.loads((args.run / "multiseed_summary.json").read_text())
            self.assertEqual(len(summary["configuration_summaries"]), 3)
            for config_summary in summary["configuration_summaries"]:
                self.assertEqual(config_summary["denominators"]["attempted"], 10)
                self.assertIsNotNone(config_summary.get("replay"))
            figures = summary["figures"]
            self.assertEqual(figures["missing_mandatory"], [])
            self.assertEqual(figures["rendered"], len(figures["mandatory"]))
            self.assertEqual(len(figures["mandatory"]), 15)
            archive = args.run / run_multiseed.ARCHIVE_NAME
            self.assertTrue(archive.is_file())
            import tarfile
            with tarfile.open(archive) as tar:
                names = tar.getnames()
            self.assertTrue(any(item.endswith("REPORT_MULTISEED.md") for item in names))
            self.assertFalse(any(item.endswith(".npz") for item in names))
            self.assertFalse(any(item.endswith(".pickle") for item in names))
            before = {folder.name: (folder / "analysis.json").stat().st_mtime_ns
                      for folder in task_dirs}
            args.resume = True
            code = run_multiseed.execute(args, modules=modules,
                                         bounds=fx.fixture_bounds(), env=env)
            self.assertEqual(code, 0)
            pool = json.loads((args.run / "pool_results.json").read_text())
            self.assertEqual(len(pool["skipped_resume"]), 33)
            after = {folder.name: (folder / "analysis.json").stat().st_mtime_ns
                     for folder in task_dirs}
            self.assertEqual(before, after)

            # Regressione di resume con guasto iniettato: un task senza
            # analysis.json e' pendente e viene RIESEGUITO, con il tentativo
            # precedente preservato sotto attempts/.
            fault_task = task_dirs[0].name
            (task_dirs[0] / "analysis.json").unlink()
            args.resume = True
            args.skip_sims = False
            code = run_multiseed.execute(args, modules=modules,
                                         bounds=fx.fixture_bounds(), env=env)
            self.assertEqual(code, 0)
            pool = json.loads((args.run / "pool_results.json").read_text())
            self.assertEqual([item["task"] for item in pool["results"]],
                             [fault_task])
            attempts = json.loads((args.run / "attempts_index.json").read_text())
            self.assertEqual([item["task"] for item in attempts["archived"]],
                             [fault_task])
            self.assertTrue((task_dirs[0] / "analysis.json").is_file())
            metrics = [path for path in (args.run / "tasks").glob("*/metrics.json")
                       if not path.parent.name.startswith("_")]
            self.assertEqual(len(metrics), 33)


if __name__ == "__main__":
    unittest.main()
