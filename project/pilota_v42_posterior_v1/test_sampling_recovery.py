"""Contratto coordinatore->export->CSV PPC e fork sicuro dei fit gia completati."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import direct_training
import feature_contract as fc
import json_safe
import make_package
import nsf_training
import ppc_run
import prior_guard
import recover_sampling as recovery
import run_identity
import run_pipeline_pilota as pipeline
import sample_export
import sbi_env
import shell_lint
import testsupport


def model_meta(seed):
    return {"features": list(fc.FEATURES_4), "theta_order": list(fc.THETA_NAMES),
            "seed": seed, "standardizer": {"mean": [0.0]*4, "std": [1.0]*4}}


class SamplingCoordinatorTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()

    def tearDown(self):
        testsupport.cleanup(self.root)

    def test_phase_exports_real_feature_payload_and_csv_is_accepted_by_ppc(self):
        targets = [{"label": label, "features": dict(zip(fc.FEATURES_4, values)),
                    "condition_provisional": condition, "window_s": [800.4, 1000.5]}
                   for label, condition, values in (
                       ("UTSA06", "CGP", [4.9354, .1079, .4602, .2356]),
                       ("UTSA00", "Bic", [2.8568, .4677, .2272, .1029]))]
        json_safe.write_json(self.root/"real/support_gate.json", {"eligible": targets})
        for fit, seed in pipeline.FITS:
            meta = model_meta(seed)
            # Distinct standardizers ensure the coordinator never substitutes
            # another model's transformation while flattening the target.
            meta["standardizer"]["mean"] = [0.2 if fit == "fit1" else -0.3]*4
            json_safe.write_json(self.root/"models"/fit/"model.json", meta)
        def load_model(folder):
            return None, object(), recovery.read(Path(folder)/"model.json")
        torch = SimpleNamespace(float32=np.float32, as_tensor=lambda x, dtype: x)
        accepted = np.full((4, 28), .5)
        with patch.object(nsf_training, "load_model", side_effect=load_model), \
             patch.object(nsf_training, "load_estimator", return_value=object()), \
             patch.object(nsf_training, "conditional_log_prob", return_value=np.zeros(4)), \
             patch.object(prior_guard, "validate_prior", return_value={
                 "minmax": np.tile([0.0, 10.0], (28, 1))}), \
             patch.object(sbi_env, "require_sbi", return_value={"torch": torch}), \
             patch.object(sample_export, "draw_box_rejected", return_value=(accepted, {
                 "proposals": 4, "cap_respected_exactly": True})):
            args = SimpleNamespace(sample_count=4, max_proposals=100)
            control = SimpleNamespace(requested=lambda: False, should_stop=lambda: False,
                                      deadline=10**12)
            reports = pipeline.phase_sampling(self.root, args, control)
        self.assertEqual(len(reports), 4)
        for fit, _ in pipeline.FITS:
            meta = recovery.read(self.root/"models"/fit/"model.json")
            for target in targets:
                out = self.root/"samples"/fit/target["label"]
                report = recovery.read(out/"sampling_report.json")
                raw, transformed, scaled = sample_export.condition(meta, target["features"])
                np.testing.assert_allclose(report["conditioning"]["raw"], raw[0])
                np.testing.assert_allclose(report["conditioning"]["standardized"], scaled[0])
                rows = ppc_run.load_fit_samples(self.root/"samples", fit, target["label"], 4)
                np.testing.assert_allclose(rows[fc.THETA_NAMES].to_numpy(), 5.0)
        plan = ppc_run.build_plan([fit for fit, _ in pipeline.FITS],
                                  [target["label"] for target in targets], 4,
                                  ppc_run.SIM_SEED_PAIRS)
        self.assertEqual(len(plan), 32)

    def test_envelope_is_not_a_flat_feature_row(self):
        target = dict(zip(fc.FEATURES_4, [5.0, .2, .5, .25]))
        with self.assertRaisesRegex(sample_export.ExportError, "Feature del bersaglio assenti"):
            sample_export.condition(model_meta(1), {"features": target})


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()
        self.source = self.root/"source"
        self.package = Path(__file__).resolve().parent
        for name in recovery.PROTECTED:
            target = self.source/"code"/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.package/name, target)
        digest = run_identity.code_manifest(self.source/"code")["digest"]
        json_safe.write_json(self.source/"run_status.json", {
            "state": "failed", "exception": "ExportError: Feature del bersaglio assenti: fixture"})
        for phase in recovery.INHERITED_PHASES:
            json_safe.write_json(self.source/"phases"/(phase+".json"), {"state": "completed"})
        json_safe.write_json(self.source/"cohort/census.json", {
            "definitive": 1024, "technical_failures": 0, "unfinished": 0})
        json_safe.write_json(self.source/"cohort/selection.json", {"n_cohort": 1024})
        (self.source/"cohort/candidates.csv").write_text("row_id,state\n1,analyzed\n")
        (self.source/"cohort/riga_0000001").mkdir()
        (self.source/"cohort/riga_0000001/simulation_raw.pickle").write_bytes(b"MUST NOT COPY")
        json_safe.write_json(self.source/"real/support_gate.json", {"eligible": [{"label": "UTSA06"}]})
        json_safe.write_json(self.source/"real/inputs_summary.json", {})
        json_safe.write_json(self.source/"selftest/selftest_report.json", {"passed": True})
        json_safe.write_json(self.source/"job_exit.json", {"exit_code": 2})
        self.fingerprint = {"code_digest": digest, "config": {"n_cohort": 1024},
                            "inputs": {}, "reused_raw": {"files": {}}, "versions": {"fixture": 1}}
        json_safe.write_json(self.source/"provenance/input_fingerprint.json", self.fingerprint)
        json_safe.write_json(self.source/"provenance/code_manifest.json", {"digest": digest})
        arrays = {"row_id": np.arange(4), "theta": np.ones((4, 28)),
                  "features": np.ones((4, 4))}
        (self.source/"staged").mkdir()
        for split in ("train", "validation", "test"):
            np.savez(self.source/"staged"/(split+".npz"), **arrays)
        for fit, seed in pipeline.FITS:
            meta = model_meta(seed)
            meta["identity"] = {"splits": {split: {
                "rows": 4, **{key+"_sha256": direct_training.sha256_array(value)
                              for key, value in arrays.items()}}
                for split in ("train", "validation", "test")}}
            json_safe.write_json(self.source/"models"/fit/"model.json", meta)
            for name in recovery.REQUIRED_MODELS[1:]:
                (self.source/"models"/fit/name).write_bytes(b"MODEL FIXTURE")
        keys = ["models/fit1/model.json", "models/fit2/model.json", "cohort/census.json",
                "real/support_gate.json", "real/inputs_summary.json",
                "provenance/input_fingerprint.json", "provenance/code_manifest.json"]
        self.contract = {"code_digest": digest, "file_sha256": {
            key: run_identity.sha256_file(self.source/key) for key in keys}}
        self.contract_patch = patch.object(recovery, "load_contract", return_value=self.contract)
        self.contract_patch.start()

    def tearDown(self):
        self.contract_patch.stop()
        testsupport.cleanup(self.root)

    def prepare(self):
        output = self.root/"recovered"
        record = recovery.prepare(self.source, output, self.package)
        return output, record

    def test_fork_preserves_models_and_skips_all_expensive_completed_phases(self):
        before = {p.relative_to(self.source).as_posix(): p.read_bytes()
                  for p in self.source.rglob("*") if p.is_file()}
        output, record = self.prepare()
        self.assertFalse((output/"cohort/riga_0000001").exists())
        self.assertFalse((output/"samples").exists())
        for phase in recovery.INHERITED_PHASES:
            self.assertTrue(pipeline.phase_done(output, phase))
            with patch.dict(pipeline.PHASE_ACTIONS, {phase: lambda *args: self.fail("rerun")}):
                pipeline.run_phase(output, phase, None, None)
        self.assertFalse(pipeline.phase_done(output, "sampling"))
        current = deepcopy(self.fingerprint)
        current["code_digest"] = "new-coordinator"
        self.assertTrue(recovery.validate_recovery(output, current, self.package))
        self.assertEqual(before, {p.relative_to(self.source).as_posix(): p.read_bytes()
                                  for p in self.source.rglob("*") if p.is_file()})

    def test_completed_models_are_required_not_retrained_when_missing(self):
        (self.source/"models/fit1/posterior.pickle").unlink()
        with self.assertRaisesRegex(recovery.RecoveryError, "Modello incompleto"):
            self.prepare()

    def test_staged_array_change_is_rejected(self):
        path = self.source/"staged/train.npz"
        with np.load(path) as z:
            data = {key: np.asarray(z[key]) for key in z.files}
        data["theta"][0, 0] += .1
        np.savez(path, **data)
        with self.assertRaisesRegex(recovery.RecoveryError, "Staging non corrispondente"):
            self.prepare()

    def test_copied_model_change_is_rejected_on_resume(self):
        output, _ = self.prepare()
        (output/"models/fit2/density_estimator.pickle").write_bytes(b"tamper")
        with self.assertRaisesRegex(recovery.RecoveryError, "Artefatto recuperato cambiato"):
            recovery.validate_recovery(output, self.fingerprint, self.package)

    def test_pipeline_preparation_validates_recovered_artifacts_before_phase_skips(self):
        output, _ = self.prepare()
        current = deepcopy(self.fingerprint)
        current["code_digest"] = "new-coordinator"
        b_run = self.root/"original_b"
        b_run.mkdir()
        json_safe.write_json(b_run/pipeline.cohort.SELECTION_FILE, {"chosen": []})
        args = SimpleNamespace(base=self.root, b_run=str(b_run), n_reuse=320)
        with patch.object(pipeline.cohort, "find_b_run", return_value=(b_run, {})), \
             patch.object(run_identity, "write_code_manifest", return_value={"digest": "new-coordinator"}), \
             patch.object(pipeline.observation, "load_utsa_inputs", return_value=([], "fixture")), \
             patch.object(pipeline, "input_paths", return_value={}), \
             patch.object(pipeline, "effective_config", return_value=current["config"]), \
             patch.object(run_identity, "build_fingerprint", return_value=current):
            self.assertEqual(pipeline.prepare_run(output, args)["code_digest"], "new-coordinator")
            (output/"models/fit1/density_estimator.pickle").write_bytes(b"changed")
            with self.assertRaisesRegex(recovery.RecoveryError, "Artefatto recuperato cambiato"):
                pipeline.prepare_run(output, args)

    def test_new_config_and_environment_are_rejected(self):
        output, _ = self.prepare()
        for field, value in (("config", {"n_cohort": 2048}), ("versions", {"fixture": 2})):
            current = deepcopy(self.fingerprint)
            current[field] = value
            with self.assertRaisesRegex(recovery.RecoveryError, "Input,ambiente o configurazione"):
                recovery.validate_recovery(output, current, self.package)

    def test_active_source_or_output_inside_source_is_rejected(self):
        (self.source/"execution.lock").write_text("busy")
        with self.assertRaisesRegex(recovery.RecoveryError, "occupato"):
            self.prepare()
        with self.assertRaisesRegex(recovery.RecoveryError, "separata"):
            recovery.prepare(self.source, self.source/"nested", self.package)

    def test_existing_output_is_not_overwritten(self):
        self.prepare()
        with self.assertRaisesRegex(recovery.RecoveryError, "non e vuota"):
            self.prepare()

    def test_recovery_launcher_uses_fork_and_existing_slurm_body(self):
        text = (self.package/"avvia_recupero_pilota.sh").read_text(encoding="utf-8")
        shell_lint.lint_text(text, require_traps=False)
        self.assertIn('recover_sampling.py', text)
        self.assertIn('avvia_pilota_v42.sh" --run "$run"', text)
        self.assertNotIn('--resume', text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
