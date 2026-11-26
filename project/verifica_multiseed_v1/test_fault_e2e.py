"""E2E integrato con guasti iniettati: traccia mancante, early-stop, timeout,
configurazione interamente mancante. Esercita la VERA pipeline (pool finto,
analisi reale, figure reali) e non solo riassunti costruiti a mano.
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
import plots_multiseed
import run_multiseed

PACKAGE = Path(__file__).resolve().parent
MISSING_CONFIG = "pert_c06_s010_0018"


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


def _unlink(path):
    path = Path(path)
    if path.exists():
        path.unlink()


class TestInjectedFaultEndToEnd(unittest.TestCase):
    def test_missing_trace_early_timeout_and_missing_config(self):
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
            self.assertEqual(run_multiseed.execute(
                args, modules=modules, bounds=fx.fixture_bounds(), env=env), 0)
            run = args.run
            # 1) traccia mancante su un task che risulta analyzed (metriche
            #    ufficiali conservate dalle features JSON).
            missing = run / "tasks" / "pert_c05_s005_0013__new03"
            _unlink(missing / "rate_trace.npz")
            _unlink(missing / "metrics.json")
            # 2) early stop senza traccia.
            early = run / "tasks" / "pert_c05_s005_0013__new04"
            _unlink(early / "rate_trace.npz")
            (early / "analysis.json").write_text(
                json.dumps({"state": "early_stopped"}), encoding="utf-8")
            (early / "status.json").write_text(
                json.dumps({"state": "early_stopped"}), encoding="utf-8")
            # 3) timeout: il worker e' stato ucciso mentre simulava.
            killed = run / "tasks" / "tr_row0887497__new07"
            _unlink(killed / "analysis.json")
            _unlink(killed / "metrics.json")
            (killed / "status.json").write_text(
                json.dumps({"state": "simulating"}), encoding="utf-8")
            # 4) configurazione interamente mancante (nessuna traccia/analisi).
            for folder in (run / "tasks").glob(MISSING_CONFIG + "__*"):
                for name in ("rate_trace.npz", "analysis.json", "status.json",
                             "metrics.json", "worker.log"):
                    _unlink(folder / name)
                _unlink(run / "logs" / (folder.name + ".log"))
            for path in (run / "features").glob(MISSING_CONFIG + "__*.json"):
                _unlink(path)
            args.skip_sims = True
            args.resume = True
            code = run_multiseed.execute(args, modules=modules,
                                         bounds=fx.fixture_bounds(), env=env)
            self.assertEqual(code, 3)
            summary = json.loads((run / "multiseed_summary.json").read_text())
            by_config = {item["task"]: item for item in
                         summary["configuration_summaries"]}
            p5 = by_config["pert_c05_s005_0013"]["denominators"]
            self.assertEqual(p5["planned"], 10)
            self.assertEqual(p5["analyzed"], 9)
            self.assertEqual(p5["early_stopped"], 1)
            self.assertEqual(p5["missing_trace"], 1)
            p6 = by_config[MISSING_CONFIG]["denominators"]
            self.assertEqual(p6["planned"], 10)
            self.assertEqual(p6["analyzed"], 0)
            self.assertEqual(p6["missing"], 10)
            self.assertEqual(p6["never_attempted"], 10)
            tr = by_config["tr_row0887497"]["denominators"]
            self.assertEqual(tr["timeout"], 1)
            self.assertEqual(tr["analyzed"], 9)
            for item in summary["configuration_summaries"]:
                if item["task"] == "pert_c05_s005_0013":
                    self.assertEqual(item["denominators"]["evaluable_temporal"], 9)
            # Una riga per OGNI task pianificato, anche nella config mancante.
            metrics = [path for path in (run / "tasks").glob("*/metrics.json")
                       if not path.parent.name.startswith("_")]
            self.assertEqual(len(metrics), 33)
            # Gallerie a slot fissi con pannelli mancanti espliciti.
            records = [json.loads(path.read_text())
                       for path in (run / "tasks").glob("*/metrics.json")
                       if not path.parent.name.startswith("_")]
            slots = plots_multiseed.slots(
                records, MISSING_CONFIG,
                {MISSING_CONFIG: "traccia assente (guasto iniettato)"})
            self.assertEqual(len(slots), 10)
            trace_spec = plots_multiseed.trace_gallery_spec(
                slots, {"plot": {}}, {"task": MISSING_CONFIG})
            self.assertEqual(len(trace_spec["cells"]), 11)
            self.assertEqual(sum(1 for cell in trace_spec["cells"][1:]
                                 if not cell["has_data"]), 10)
            figures = summary["figures"]
            self.assertEqual(figures["missing_mandatory"], [])
            self.assertEqual(figures["rendered"], len(figures["mandatory"]))
            report = (run / "REPORT_MULTISEED.md").read_text()
            self.assertIn("missing_trace", report)
            self.assertIn("10 slot FISSI", report)


if __name__ == "__main__":
    unittest.main()
