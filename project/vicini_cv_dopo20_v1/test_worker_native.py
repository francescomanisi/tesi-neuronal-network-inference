"""Worker reale con Brian2/AutoMIND sostituiti e misura sostituita.

Verifica: 200 unita native a 25 kHz (mai MEA60), identita fisica e semi,
nessuna mutazione dell'ingresso salvato, raw originale non risimulato,
rifiuto di raw con hash diverso, spike salvati per il raster.
"""
from copy import deepcopy
import json
from pathlib import Path
import pickle
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import feature_contract as fc
import json_safe
import misure_dopo20 as md
import prior_guard
import testsupport
import vicini_cv as v


class Quantity(np.ndarray):
    def __new__(cls, values, dim="s"):
        result = np.asarray(values).view(cls)
        result.dim = dim
        return result

    def __array_finalize__(self, obj):
        self.dim = getattr(obj, "dim", None)

    def __reduce__(self):
        return Quantity, (np.asarray(self), self.dim)


def parameters():
    params = {"params_settings": {"network_type": "adex_clustered", "random_seed": 1,
                                  "batch_seed": 2, "sim_time": Quantity(200.1)},
              "params_analysis": {"early_stopped": False, "t_early_stop": Quantity(5.1)}}
    for name in fc.THETA_NAMES:
        group, key = name.split(".")
        params.setdefault(group, {})[key] = 1.0
    params["params_net"].update(n_clusters=3.0, R_pe2e=5.0, R_Qe2e=1.021992)
    params["params_Epop"].update(C=Quantity(1e-10, "F"), Q_ge=Quantity(1.9e-9, "S"))
    return params


def run_like_native(params, early=False):
    pop, net = params["params_Epop"], params["params_net"]
    pop["Q_ge_out"] = pop["Q_ge"]
    pop["Q_ge_in"] = pop["Q_ge"] * net["R_Qe2e"]
    if early:
        params["params_analysis"]["early_stopped"] = True
        params["params_settings"]["sim_time"] = Quantity(5.1)
    spikes = {"exc_spikes": {i: np.array([1.0 + i * 1e-3, 30.0, 199.0]) for i in range(200)},
              "inh_spikes": {i: np.array([2.0]) for i in range(50)}}
    return params, spikes, {}


class NativeWorkerTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory("vicini_cv_worker_")
        self.output = self.root / "out"
        self.params = parameters()
        self.options = self.root / "mk1.pickle"
        self.options.write_bytes(pickle.dumps(self.params))
        self.prior = self.root / "prior.pickle"
        self.prior.write_bytes(b"prior")
        self.simulations = 0
        self.corrupt = False
        self.early = False
        self.measured = []
        modules = {name: ModuleType(name) for name in
                   ("brian2", "automind", "automind.sim", "automind.utils",
                    "automind.sim.b2_interface", "automind.sim.runners", "automind.utils.data_utils")}
        modules["brian2"].start_scope = lambda: None
        modules["automind.sim.b2_interface"].set_b2_cache = lambda *a: None
        modules["automind.sim.runners"].run_simulator = self.simulate
        modules["automind.utils.data_utils"].fill_params_dict = lambda p, f, prior, n: deepcopy(p)
        modules["automind"].sim = modules["automind.sim"]
        modules["automind"].utils = modules["automind.utils"]
        modules["automind.sim"].b2_interface = modules["automind.sim.b2_interface"]
        modules["automind.sim"].runners = modules["automind.sim.runners"]
        modules["automind.utils"].data_utils = modules["automind.utils.data_utils"]
        self.patches = [patch.dict("sys.modules", modules),
                        patch.object(prior_guard, "load_prior",
                                     return_value=(SimpleNamespace(as_dict={}), "sha", True)),
                        patch.object(md, "measure_native", side_effect=self.measure)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        testsupport.cleanup(self.root)

    def simulate(self, params):
        self.simulations += 1
        result = run_like_native(params, self.early)
        if self.corrupt:
            params["params_Epop"]["C"] *= 1.001
        return result

    def measure(self, trains, fs, duration, template, folder, options_path, targets):
        self.measured.append((len(trains), fs, duration))
        times = [25.0, 28.0, 32.0, 35.0]
        records = {"v42": {"state": "measured", "detected": 4, "features": {},
                           "burst": {"anchored": 4, "times_s": times}},
                   "originale": {"state": "measured", "detected": 3, "features": {}}}
        return {"measurements": records, "late": md.late_stats(times), "per_burst": {},
                "D_late": {}}

    def setup_run(self, kind, change_raw=False):
        spec = deepcopy(v.read(v.HERE / "PROTOCOLLO.json"))
        spec["inputs"]["mk1_options"] = {"path": str(self.options), "sha256": v.sha(self.options)}
        spec["inputs"]["prior"] = {"path": str(self.prior), "sha256": v.sha(self.prior)}
        c = spec["circuits"][0]
        raw = self.root / "raw.pickle"
        saved = self.root / "params.pickle"
        expected = deepcopy(self.params)
        expected["params_settings"].update(random_seed=c["original_random_seed"],
                                           batch_seed=c["original_batch_seed"])
        saved.write_bytes(pickle.dumps(expected))
        raw.write_bytes(pickle.dumps(run_like_native(deepcopy(expected), self.early)))
        c["raw"] = {"path": str(raw), "sha256": v.sha(raw)}
        c["params"] = {"path": str(saved), "sha256": v.sha(saved)}
        if change_raw:
            raw.write_bytes(pickle.dumps(run_like_native(deepcopy(self.params))))
        plan = v.make_plan(spec)
        self.output.mkdir(exist_ok=True)
        for item in plan:
            if "identity" in item:
                folder = self.output / "tasks" / item["task"]
                folder.mkdir(parents=True, exist_ok=True)
                json_safe.write_json(folder / "identity.json", item["identity"])
        json_safe.write_json(self.output / "plan.json", plan)
        json_safe.write_json(self.output / "protocol_resolved.json", spec)
        task = {"original": c["task"] + "_originale", "fresh": c["task"] + "_seme2",
                "real": "reale_sara_glut"}[kind]
        return task, self.output / "tasks" / task

    def status(self, folder):
        return json.loads((folder / "status.json").read_text(encoding="utf-8"))

    def test_fresh_simulation_uses_fresh_seeds_and_200_native_units(self):
        task, folder = self.setup_run("fresh")
        self.assertEqual(v.worker(self.output, task), 0, (folder / "status.json").read_text())
        self.assertEqual(self.simulations, 1)
        self.assertEqual(self.measured, [(200, 25000.0, 200.1)])
        saved = pickle.loads((folder / "params_input.pickle").read_bytes())
        self.assertEqual(saved["params_settings"]["random_seed"], 202610212)
        self.assertEqual(saved["params_settings"]["batch_seed"], 202610312)
        self.assertNotIn("Q_ge_in", saved["params_Epop"])
        self.assertTrue(json.loads((folder / "identity_report.json").read_text())["ok"])
        self.assertEqual(self.status(folder)["state"], "analyzed")
        with np.load(folder / "spikes_native.npz", allow_pickle=False) as z:
            self.assertEqual(int(z["n_units"]), 200)
            self.assertEqual(len(z["times"]), 600)
        analysis = json.loads((folder / "analysis.json").read_text())
        self.assertEqual(analysis["late"]["n_late"], 4)

    def test_physical_mutation_is_rejected(self):
        task, folder = self.setup_run("fresh")
        self.corrupt = True
        self.assertEqual(v.worker(self.output, task), 3)
        self.assertEqual(self.status(folder)["state"], "reuse_mismatch")
        self.assertEqual(self.measured, [])

    def test_original_raw_is_measured_without_resimulation(self):
        task, folder = self.setup_run("original")
        self.assertEqual(v.worker(self.output, task), 0, (folder / "status.json").read_text())
        self.assertEqual(self.simulations, 0)
        self.assertEqual(self.measured, [(200, 25000.0, 200.1)])
        self.assertFalse((folder / "simulation_raw.pickle").exists())

    def test_changed_original_raw_is_a_technical_failure(self):
        task, folder = self.setup_run("original", change_raw=True)
        self.assertEqual(v.worker(self.output, task), 3)
        self.assertEqual(self.status(folder)["state"], "crash_review_required")
        self.assertEqual(self.measured, [])

    def test_early_stop_is_definitive_and_identity_checked(self):
        self.early = True
        task, folder = self.setup_run("fresh")
        self.assertEqual(v.worker(self.output, task), 0)
        self.assertEqual(self.status(folder)["state"], "early_stopped")
        self.assertEqual(self.measured, [])

    def test_real_target_uses_bundled_spikes(self):
        task, folder = self.setup_run("real")
        self.assertEqual(v.worker(self.output, task), 0, (folder / "status.json").read_text())
        self.assertEqual(self.measured, [(60, 25000.0, 200.1)])
        self.assertEqual(self.simulations, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
