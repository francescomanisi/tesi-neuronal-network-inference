"""Contratto dei parametri di ingresso/uscita, inclusi i worker completi."""
from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import cohort_task
import feature_contract as fc
import json_safe
import mk1_backend
import observation
import prior_guard
import simulator_contract
import testsupport


class Quantity(np.ndarray):
    def __new__(cls, values, dim="s"):
        result = np.asarray(values).view(cls)
        result.dim = dim
        return result

    def __array_finalize__(self, obj):
        self.dim = getattr(obj, "dim", None)

    def __reduce__(self):
        return Quantity, (np.asarray(self), self.dim)

    def tolist(self):
        raise AssertionError("Non invocare tolist della Quantity")


def parameters():
    params = {"params_settings": {"network_type": "adex_clustered",
              "random_seed": 19053, "batch_seed": 9384927,
              "sim_time": Quantity(200.1)},
              "params_analysis": {"early_stopped": False,
                                  "t_early_stop": Quantity(5.1)}}
    for name in fc.THETA_NAMES:
        group, key = name.split(".")
        params.setdefault(group, {})[key] = 1.0
    params["params_net"].update(n_clusters=3.0, R_pe2e=5.0, R_Qe2e=1.021992)
    params["params_Epop"].update(C=Quantity(1e-10, "F"),
                                Q_ge=Quantity(1.911930322647095e-9, "S"))
    return params


def mutate_like_native_runner(params):
    pop, net = params["params_Epop"], params["params_net"]
    pop["Q_ge_out"] = pop["Q_ge"]
    pop["Q_ge_in"] = pop["Q_ge"] * net["R_Qe2e"]
    params["params_settings"]["real_run_time"] = 1.23
    spikes = {"exc_spikes": {index: np.array([1.0, 3.0, 5.0])
                             for index in range(200)}}
    return params, spikes, {}


class IdentityTest(unittest.TestCase):
    def setUp(self):
        self.params = parameters()

    def test_native_derived_weights_are_verified_and_original_28_remain_required(self):
        raw, _, _ = mutate_like_native_runner(deepcopy(self.params))
        report = cohort_task.identity_report(self.params, deepcopy(self.params), raw)
        self.assertTrue(report["ok"], report["problems"])
        self.assertEqual(len(report["derived_runtime_fields"]), 2)
        self.assertEqual(report["prior_fields_required"], 28)
        self.assertEqual(report["prior_fields_missing"], [])
        json.loads(json_safe.dumps(report))

    def test_wrong_derived_value_dimension_missing_and_unknown_extra_are_rejected(self):
        for mode in ("wrong_value", "wrong_dim", "missing", "unknown_extra"):
            with self.subTest(mode=mode):
                raw, _, _ = mutate_like_native_runner(deepcopy(self.params))
                if mode == "wrong_value": raw["params_Epop"]["Q_ge_in"] *= 1.01
                if mode == "wrong_dim": raw["params_Epop"]["Q_ge_in"] = Quantity(2e-9, "V")
                if mode == "missing": del raw["params_Epop"]["Q_ge_in"]
                if mode == "unknown_extra": raw["params_Epop"]["unexpected"] = 7.0
                self.assertFalse(cohort_task.identity_report(self.params, self.params, raw)["ok"])

    def test_real_changes_in_every_prior_field_are_rejected(self):
        for name in fc.THETA_NAMES:
            with self.subTest(name=name):
                raw, _, _ = mutate_like_native_runner(deepcopy(self.params))
                group, key = name.split(".")
                raw[group][key] *= 1.001
                self.assertFalse(cohort_task.identity_report(self.params, self.params, raw)["ok"])

    def test_homogeneous_network_has_no_derived_weight_requirement(self):
        for update in ({"n_clusters": 1.9}, {"R_pe2e": 1.0}):
            params = deepcopy(self.params)
            params["params_net"].update(update)
            signature, derived = observation.simulator_signature(params)
            self.assertEqual(derived, [])
            self.assertNotIn("params_Epop/Q_ge_in", signature)
            self.assertTrue(cohort_task.identity_report(params, params, params)["ok"])

    def test_documented_early_stop_keeps_identity_but_wrong_duration_does_not(self):
        raw, _, _ = mutate_like_native_runner(deepcopy(self.params))
        raw["params_analysis"]["early_stopped"] = True
        raw["params_settings"]["sim_time"] = Quantity(5.1)
        self.assertTrue(cohort_task.identity_report(self.params, self.params, raw)["ok"])
        raw["params_settings"]["sim_time"] = Quantity(6.1)
        self.assertFalse(cohort_task.identity_report(self.params, self.params, raw)["ok"])

    def test_pinned_author_source_contains_exact_clustered_formulas(self):
        # Minimal copy of the critical source fragment, independent of installed
        # scientific packages. Runtime selftest checks the actual installed code.
        source = 'def adaptive_exp_net_clustered(all_param_dict):\n'
        source += '    if ' + simulator_contract.CONDITION + ':\n        pass\n    else:\n'
        source += ''.join('        ' + line + '\n' for line in simulator_contract.ASSIGNMENTS)
        self.assertTrue(simulator_contract.verify_source(source)["verified"])
        with self.assertRaises(simulator_contract.SimulatorContractError):
            simulator_contract.verify_source(source.replace('Q_ge_out *', 'Q_ge_out +'))


class WorkerContractTest(unittest.TestCase):
    """Esegue i worker veri; sostituisce solo Brian/AutoMIND e l'estrattore numerico.

    I/O pickle/JSON/NPZ, identita, raggruppamento e gestione degli stati sono reali.
    Nessuna prestazione scientifica viene certificata da questa fixture.
    """
    def setUp(self):
        self.root = testsupport.temporary_directory()
        self.params = parameters()
        self.params_file = self.root / "mk1.pickle"
        self.params_file.write_bytes(pickle.dumps(self.params))
        self.simulations = 0
        self.corrupt = False
        modules = {name: ModuleType(name) for name in
                   ("brian2", "automind", "automind.sim", "automind.utils",
                    "automind.sim.b2_interface", "automind.sim.runners",
                    "automind.utils.data_utils")}
        modules["brian2"].start_scope = lambda: None
        modules["automind.sim.b2_interface"].set_b2_cache = lambda *args: None
        modules["automind.sim.runners"].run_simulator = self.simulate
        modules["automind.utils.data_utils"].fill_params_dict = (
            lambda params, frame, prior, count: deepcopy(params))
        self.patch_modules = patch.dict("sys.modules", modules)
        self.patch_prior = patch.object(prior_guard, "load_prior", return_value=(
            SimpleNamespace(as_dict={}), "sha", True))
        self.patch_backend = patch.object(mk1_backend, "Backend", return_value=self)
        self.patch_modules.start(); self.patch_prior.start(); self.patch_backend.start()

    def tearDown(self):
        self.patch_backend.stop(); self.patch_prior.stop(); self.patch_modules.stop()
        testsupport.cleanup(self.root)

    def simulate(self, params):
        self.simulations += 1
        self.assertIsNot(params, self.params)
        result = mutate_like_native_runner(params)
        if self.corrupt:
            params["params_Epop"]["C"] *= 1.001
        return result

    def extract(self, channels, fs, duration):
        self.assertEqual(len(channels), 60)
        features = dict(zip(fc.FEATURES_4, [10.0, 0.2, 0.5, 0.25]))
        record = {"state": "measured", "outcome": {"state": "measured"},
                  "features": features, "feature_order": list(fc.FEATURES_4),
                  "rate": {"negative_samples": 0}, "burst": {"anchored": 5},
                  "detection": {}, "anchor_rejections": [], "provenance": {}}
        trace = {"t": np.arange(1000)*0.2, "rate": np.ones(1000),
                 "burst_times": np.arange(5.0), "burst_heights": np.ones(5)}
        return record, trace

    def prepare(self, mode="new", local_raw=False, early=False):
        folder = self.root / "task"
        folder.mkdir(exist_ok=True)
        raw = self.root / "source_raw.pickle"
        saved = self.root / "source_params.pickle"
        saved.write_bytes(pickle.dumps(self.params))
        result = mutate_like_native_runner(deepcopy(self.params))
        if early:
            result[0]["params_analysis"]["early_stopped"] = True
            result[0]["params_settings"]["sim_time"] = Quantity(5.1)
        raw.write_bytes(pickle.dumps(result))
        identity = {"row_id": 212, "theta": [1.0]*28,
                    "random_seed": 19053, "batch_seed": 9384927,
                    "mode": mode, "raw_path": str(raw), "params_path": str(saved)}
        json_safe.write_json(folder / "identity.json", identity)
        if local_raw:
            (folder / "simulation_raw.pickle").write_bytes(raw.read_bytes())
            (folder / "params_input.pickle").write_bytes(saved.read_bytes())
        return folder, raw

    def run_cohort(self, mode="new", local_raw=False, early=False):
        folder, raw = self.prepare(mode, local_raw, early)
        state = cohort_task.run_task(folder, self.params_file, self.params_file,
                                     self.root/"prior", "sha", mode,
                                     raw if mode == "reuse" else None, self.root/"cache")
        return folder, state


    def assert_analyzed(self, folder, state):
        if state != "analyzed":
            self.fail((folder/"status.json").read_text(encoding="utf-8"))
        self.assertTrue((folder/"rate_trace.npz").is_file())
        self.assertTrue(json.loads((folder/"identity_report.json").read_text())["ok"])
        self.assertEqual(json.loads((folder/"analysis.json").read_text())["state"], "analyzed")

    def test_existing_reused_worker_completes_with_derived_quantities(self):
        folder, state = self.run_cohort("reuse")
        self.assert_analyzed(folder, state)
        self.assertEqual(self.simulations, 0)

    def test_new_worker_completes_without_mutating_saved_input(self):
        folder, state = self.run_cohort()
        self.assert_analyzed(folder, state)
        self.assertEqual(self.simulations, 1)
        saved = pickle.loads((folder/"params_input.pickle").read_bytes())
        self.assertNotIn("Q_ge_in", saved["params_Epop"])

    def test_real_mutation_in_new_simulation_is_detected(self):
        self.corrupt = True
        folder, state = self.run_cohort()
        self.assertEqual(state, "reuse_mismatch")
        self.assertFalse(json.loads((folder/"identity_report.json").read_text())["ok"])

    def test_local_raw_is_verified_and_analyzed_without_resimulation(self):
        folder, state = self.run_cohort(local_raw=True)
        self.assert_analyzed(folder, state)
        self.assertEqual(self.simulations, 0)

    def test_reused_early_stop_is_a_legitimate_exclusion(self):
        folder, state = self.run_cohort("reuse", early=True)
        self.assertEqual(state, "early_stopped")
        self.assertTrue(json.loads((folder/"identity_report.json").read_text())["ok"])

    def prepare_trial(self):
        import prova_ufficiale as trial
        folder,_=self.prepare()
        (self.root/'tasks').mkdir()
        folder.rename(self.root/'tasks/one')
        (self.root/'code').mkdir()
        spec=json.loads((Path(trial.__file__).parent/'PROTOCOLLO.json').read_text())
        spec['inputs']['mk1_options']['path']=str(self.params_file)
        spec['inputs']['prior']={'path':str(self.root/'prior'),'sha256':'sha'}
        json_safe.write_json(self.root/'code/PROTOCOLLO.json',spec)
        json_safe.write_json(self.root/'plan.json',[{'task':'one'}])
        return trial,self.root/'tasks/one'

    def native_extract(self,spikes,params):
        import pandas as pd
        self.assertIn('t_end',spikes)
        self.assertIn('Q_ge_in',params['params_Epop'])
        frame=pd.DataFrame([dict(zip(fc.FEATURES_4,[10.,.2,.5,.25]))])
        rates={'t_ds':np.arange(1000)*.2,'avgpop_rate':np.ones(1000)}
        burst={'burst_times':np.arange(5.),'burst_heights':np.ones(5)}
        return frame,rates,burst

    def test_official_trial_wrapper_preserves_native_and_proxy_views(self):
        trial,folder=self.prepare_trial()
        module=ModuleType('automind.utils.analysis_utils')
        module.compute_spike_burst_features=self.native_extract
        with patch.dict('sys.modules',{'automind.utils.analysis_utils':module}):
            self.assertEqual(trial.worker(self.root,'one'),0)
        self.assert_analyzed(folder,'analyzed')
        self.assertTrue((folder/'native_rate_trace.npz').is_file())
        self.assertEqual(json.loads((folder/'native_analysis.json').read_text())['detected'],5)
        self.assertEqual(self.simulations,1)

    def test_official_trial_wrapper_rejects_physical_mutation_before_native_analysis(self):
        trial,folder=self.prepare_trial();self.corrupt=True
        self.assertEqual(trial.worker(self.root,'one'),3)
        self.assertEqual(json.loads((folder/'status.json').read_text())['state'],'reuse_mismatch')
        self.assertFalse((folder/'native_rate_trace.npz').exists())

    def test_official_trial_wrapper_handles_early_stop_as_censored_not_duration_failure(self):
        trial,folder=self.prepare_trial()
        def early(params):
            result=mutate_like_native_runner(params)
            params['params_analysis']['early_stopped']=True
            params['params_settings']['sim_time']=Quantity(5.1)
            return result
        module=sys.modules['automind.sim.runners']
        with patch.object(module,'run_simulator',side_effect=early):
            self.assertEqual(trial.worker(self.root,'one'),0)
        self.assertEqual(json.loads((folder/'status.json').read_text())['state'],'early_stopped')
        self.assertEqual(json.loads((folder/'native_analysis.json').read_text())['state'],'early_stopped')



if __name__ == "__main__":
    unittest.main(verbosity=2)
