"""Manifest, terminatori LF, import di ogni modulo, launcher e lock del round mirato."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json_safe
import round_protocol as rp
import run_round
import verifica_pacchetto

PACKAGE = Path(__file__).resolve().parent
PRIOR_SHA = "a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
TEXT_SUFFIXES = (".py", ".sh", ".slurm", ".json", ".md", ".txt", ".csv")


def read(name):
    data = (PACKAGE / name).read_bytes()
    if b"\r" in data:
        raise AssertionError("CR in " + name)
    return data.decode("utf-8")


def package_files():
    return sorted(path for path in PACKAGE.rglob("*") if path.is_file()
                  and "__pycache__" not in path.parts and path.suffix != ".pyc")


class TestManifest(unittest.TestCase):
    def test_every_file_uses_lf_and_ends_with_newline(self):
        bad = []
        for path in package_files():
            data = path.read_bytes()
            if b"\r" in data or not data.endswith(b"\n"):
                bad.append(path.name)
        self.assertEqual(bad, [])

    def test_manifest_covers_exactly_the_package_files(self):
        listed = dict(reversed(line.split("  ", 1))
                      for line in read("SHA256SUMS").splitlines() if line.strip())
        on_disk = sorted(path.name for path in package_files()
                         if path.name != "SHA256SUMS")
        self.assertEqual(sorted(listed), on_disk)
        for name, digest in listed.items():
            self.assertEqual(hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest(),
                             digest, name)
        self.assertGreater(verifica_pacchetto.verify(PACKAGE), 25)

    def test_frozen_sources_declare_the_vendored_digests(self):
        frozen = json.loads(read("FROZEN_SOURCES.json"))
        self.assertIn("sources", frozen)
        self.assertGreaterEqual(len(frozen["sources"]), 18)
        for entry in frozen["sources"]:
            path = PACKAGE / entry["file"]
            self.assertTrue(path.is_file(), entry["file"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             entry["sha256"], entry["file"])


class TestEveryModuleImports(unittest.TestCase):
    """Ogni modulo deve importarsi anche in un processo NUOVO, senza brian2.

    Il primo lancio di `esplorazione_morfologia_v1` falli' perche'
    `timeout_guard` importava `run_state`, non copiato: i test con simulatore
    finto non lo importavano mai. Qui ogni modulo viene importato in un
    sottoprocesso separato.
    """

    def test_every_module_imports_in_a_fresh_process(self):
        modules = sorted(path.stem for path in PACKAGE.glob("*.py")
                         if not path.stem.startswith("test_"))
        self.assertGreater(len(modules), 8)
        code = ("import importlib, sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "assert 'brian2' not in sys.modules\n"
                "module = importlib.import_module(sys.argv[2])\n"
                "print('ok', module.__name__)\n")
        failures = {}
        for stem in modules:
            completed = subprocess.run([sys.executable, "-c", code, str(PACKAGE), stem],
                                       capture_output=True, text=True,
                                       cwd=str(PACKAGE))
            if completed.returncode != 0:
                failures[stem] = (completed.stderr or completed.stdout)[-400:]
        self.assertEqual(failures, {})
        self.assertNotIn("brian2", sys.modules)


class TestLaunchers(unittest.TestCase):
    def test_shell_syntax_when_a_shell_is_available(self):
        shell = shutil.which("bash") or shutil.which("sh")
        if shell is None:
            self.skipTest("nessuna shell bash/sh nell'ambiente locale; il job la "
                          "verifica all'avvio con `-m unittest`")
        for name in ("avvia_round_mirato.sh", "riprendi_round_mirato.sh",
                     "lancio_round_mirato.slurm"):
            completed = subprocess.run([shell, "-n", str(PACKAGE / name)],
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, name + completed.stderr[-400:])

    def test_launcher_structure_and_no_writes_into_the_code_directory(self):
        text = read("avvia_round_mirato.sh")
        self.assertIn("set -euo pipefail", text)
        self.assertEqual(text.count('job="$(sbatch'), 1)
        self.assertIn("--job-name=round_mirato_job1", text)
        self.assertIn("--partition=ulow", text)
        self.assertIn("--mem=40G", text)
        self.assertIn(PRIOR_SHA, text)
        self.assertIn("5065886_MK1_params_dict_analysis_updated.pickle", text)
        self.assertIn("round_mirato", text)
        copy_marker = text.index('"$package_dir"/SHA256SUMS "$code/"')
        after_copy = text[copy_marker:]
        for line in after_copy.splitlines():
            self.assertNotRegex(line, r'>\s*"\$code/')
        for forbidden in ("run_pipeline", "nsf_training", "rm -rf", "pip install",
                          "git ", "curl ", "wget ", "5065886_posterior.pickle"):
            self.assertNotIn(forbidden, text)
        self.assertIn('cat >"$run/LAUNCH_COMMAND_round_$stamp.txt"', text)

    def test_job_runs_verifier_and_tests_before_the_round(self):
        job = read("lancio_round_mirato.slurm")
        launch = job.index('"$code/run_round.py"')
        self.assertLess(job.index('"$code/verifica_pacchetto.py"'), launch)
        self.assertLess(job.index("-m unittest discover"), launch)
        self.assertIn("--drop-raw", read("run_round.py"))
        self.assertIn("--time-budget-hours", job)
        self.assertIn("--resume", job)
        self.assertIn('extra="${9:-}"', job)
        self.assertIn("forward_signal", job)
        for signal_name in ("USR1", "TERM", "INT"):
            self.assertIn("forward_signal " + signal_name, job)
        self.assertIn('kill "-$sig" "$child"', job)
        self.assertIn("job_exit_slurm.json", job)
        self.assertNotIn("set -euo pipefail", job)
        self.assertIn('preflight_failure "verifica_pacchetto"', job)
        self.assertIn('preflight_failure "unittest"', job)
        self.assertIn("round_mirato_preflight_fallito.tar.gz", job)

    def test_resume_launcher_reuses_the_same_run_read_only(self):
        text = read("riprendi_round_mirato.sh")
        self.assertIn("set -euo pipefail", text)
        self.assertEqual(text.count('job="$(sbatch'), 1)
        self.assertIn("plan.json", text)
        self.assertIn('reference_run="$("$python_bin" -c', text)
        self.assertIn("--recover-stale-lock", text)
        for forbidden in ("rm -rf", "pip install", "git ", "mkdir -p -- \"$run\""):
            self.assertNotIn(forbidden, text)


class TestProtocol(unittest.TestCase):
    def test_committed_protocol_matches_the_module(self):
        committed = json.loads(read(rp.PROTOCOL_FILE))
        self.assertEqual(committed, rp.as_dict())

    def test_protocol_declares_no_training_and_the_frozen_definitions(self):
        protocol = rp.as_dict()
        self.assertFalse(protocol["new_training"])
        self.assertEqual(protocol["dataset"]["stratum_with_subpeaks"], 1000)
        self.assertEqual(protocol["dataset"]["stratum_without_subpeaks"], 500)
        self.assertEqual(protocol["perturbation"]["total"], 500)
        self.assertEqual(protocol["perturbation"]["centers_ranks"], [5, 6, 12, 13, 23, 30])
        self.assertEqual(protocol["perturbation"]["sigmas"], [0.05, 0.1])
        self.assertEqual(protocol["spectral"]["denominator_hz"], [0.5, 8.0])
        self.assertTrue(protocol["spectral"]["dc_excluded"])
        self.assertEqual(protocol["spectral"]["bands_hz"],
                         [[0.5, 1.0], [1.0, 2.0], [2.0, 4.0], [4.0, 8.0]])
        self.assertEqual(protocol["reverb"]["window_s"], [0.6, 2.5])
        self.assertEqual(protocol["reverb"]["min_separation_s"], 0.25)
        self.assertEqual(protocol["classifier"]["max_depth"], 3)
        self.assertEqual(protocol["distance"]["scales"]["reverb_count"], 1.0)
        self.assertIn("proposal", protocol["perturbation"]["nature"].lower())


class TestReconciliation(unittest.TestCase):
    def test_reproduction_diff_flags_exact_and_divergent_rows(self):
        csv_features = {name: 1.0 for name in run_round.fc.FEATURES_6}
        same = run_round.reproduction_diff(csv_features, dict(csv_features))
        self.assertTrue(same["reproduced_exact"])
        self.assertTrue(same["within_5pct"])
        self.assertAlmostEqual(same["max_relative_diff"], 0.0)
        divergent = dict(csv_features)
        divergent["burst_interval_mean"] = 1.5
        changed = run_round.reproduction_diff(csv_features, divergent)
        self.assertFalse(changed["within_5pct"])
        self.assertAlmostEqual(changed["max_relative_diff"], 0.5, places=6)
        incomplete = dict(csv_features)
        incomplete.pop("burst_width_mean")
        partial = run_round.reproduction_diff(csv_features, incomplete)
        self.assertFalse(partial["reproduced_exact"])
        self.assertEqual(partial["n_features"], 5)
        self.assertIn("non applicabile",
                      run_round.reproduction_diff(None, csv_features)["state"])

    def test_joint_flag_uses_preregistered_thresholds(self):
        reference = {key: 1.0 for key in rp.DISTANCE["scales"]}
        good = {"task": "good", "group": "training", "flat": dict(reference),
                "screening_error": {name: 0.1 for name in run_round.fc.FEATURES_4}}
        bad = {"task": "bad", "group": "training",
               "flat": {key: value + 5.0 for key, value in reference.items()},
               "screening_error": {name: 3.0 for name in run_round.fc.FEATURES_4}}
        missing = {"task": "missing", "group": "training",
                   "flat": {key: None for key in reference},
                   "screening_error": {name: 0.1 for name in run_round.fc.FEATURES_4}}
        summary = run_round.joint_summary([good, bad, missing], reference)
        self.assertEqual(summary["n_evaluable"], 2)
        self.assertEqual(summary["n_excluded"], 1)
        self.assertEqual(summary["n_temporally_compatible"], 1)
        self.assertEqual(summary["n_shape_close"], 1)
        self.assertEqual(summary["n_joint_compatible"], 1)
        self.assertEqual(summary["tasks_joint_compatible"], ["good"])
        self.assertEqual(summary["thresholds"]["temporal"], 1.0)


class TestRunLock(unittest.TestCase):
    def test_live_lock_is_preserved_and_a_second_submission_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            lock = run_round.acquire_lock(run)
            before = lock.path.read_text(encoding="utf-8")
            with self.assertRaises(run_round.RunLockError):
                run_round.acquire_lock(run)
            # La contesa NON tocca il lock vivo ne' il suo contenuto.
            self.assertTrue(lock.path.is_file())
            self.assertEqual(lock.path.read_text(encoding="utf-8"), before)
            self.assertTrue(lock.release())
            self.assertFalse(lock.path.exists())

    def test_foreign_host_lock_fails_closed_even_with_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            path = run / run_round.LOCK_NAME
            path.write_text(json.dumps({"token": "x", "pid": os.getpid(),
                                        "host": "un-altro-host"}), encoding="utf-8")
            for recover in (False, True):
                with self.assertRaises(run_round.RunLockError):
                    run_round.acquire_lock(run, recover_stale=recover)
            self.assertTrue(path.is_file())

    def test_dead_same_host_lock_needs_explicit_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            path = run / run_round.LOCK_NAME
            path.write_text(json.dumps({"token": "x", "pid": 999999999,
                                        "host": socket.gethostname()}),
                            encoding="utf-8")
            with self.assertRaises(run_round.RunLockError):
                run_round.acquire_lock(run)
            self.assertTrue(path.is_file())
            lock = run_round.acquire_lock(run, recover_stale=True)
            self.assertTrue(lock.owned())
            self.assertTrue(lock.release())

    def test_release_never_deletes_another_owners_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            lock = run_round.acquire_lock(run)
            foreign = {"token": "altro-proprietario", "pid": os.getpid(),
                       "host": socket.gethostname()}
            lock.path.write_text(json.dumps(foreign), encoding="utf-8")
            self.assertFalse(lock.release())
            self.assertTrue(lock.path.is_file())

    def test_run_must_be_disjoint_from_the_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "reference"
            reference.mkdir()
            for candidate in (reference, reference / "dentro", root):
                with self.assertRaises(ValueError):
                    run_round.assert_run_disjoint(candidate, reference)
            result = run_round.assert_run_disjoint(root / "round_mirato", reference)
            self.assertEqual(result["run"], str((root / "round_mirato").resolve()))


class TestResumeProvenance(unittest.TestCase):
    def _fingerprint(self):
        return {"sha256": "f1", "reference_inputs_sha256": "r1",
                "params": {"path": "/x/params.pickle", "sha256": "pa"},
                "prior_sha256": "pr", "prior_bounds_sha256": "b",
                "code_sha256": "c", "protocol_sha256": "pr2", "plan_sha256": "p1"}

    def test_resume_refuses_changed_plan_inputs_params_or_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            plan = {"sha256": "p1", "reference_run_fingerprint_sha256": "r1"}
            fingerprint = self._fingerprint()
            run_round.write_plan(run, plan)
            json_safe.write_json(run / "resume_fingerprint.json", fingerprint)
            reference = {"sha256": "r1"}
            self.assertEqual(
                run_round.verify_resume(run, plan, reference, fingerprint)["state"],
                "resume")
            with self.assertRaises(RuntimeError):
                run_round.verify_resume(run, {"sha256": "altro"}, reference, fingerprint)
            with self.assertRaises(RuntimeError):
                run_round.verify_resume(run, plan, {"sha256": "altro"}, fingerprint)
            for key, value in (("params", {"path": "/x/params.pickle",
                                           "sha256": "diverso"}),
                               ("code_sha256", "diverso"),
                               ("prior_sha256", "diverso"),
                               ("prior_bounds_sha256", "diverso"),
                               ("protocol_sha256", "diverso")):
                changed = dict(fingerprint)
                changed[key] = value
                with self.assertRaises(RuntimeError):
                    run_round.verify_resume(run, plan, reference, changed)

    def test_resume_refuses_when_provenance_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            plan = {"sha256": "p1", "reference_run_fingerprint_sha256": "r1"}
            run_round.write_plan(run, plan)
            with self.assertRaises(RuntimeError):
                run_round.verify_resume(run, plan, {"sha256": "r1"},
                                        self._fingerprint())

    def test_code_fingerprint_changes_when_a_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = Path(tmp) / "code"
            code.mkdir()
            (code / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
            (code / "data.json").write_text('{"a": 1}\n', encoding="utf-8")
            first = run_round.code_fingerprint(code)
            self.assertEqual(first["n_files"], 2)
            (code / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
            second = run_round.code_fingerprint(code)
            self.assertNotEqual(first["sha256"], second["sha256"])

    def test_prepared_duration_contract(self):
        good = {"params_settings": {"sim_time": 200.1}}
        seconds, problem = run_round.prepared_duration_seconds(good)
        self.assertIsNone(problem)
        self.assertAlmostEqual(seconds, 200.1)
        bad = {"params_settings": {"sim_time": 190.0}}
        seconds, problem = run_round.prepared_duration_seconds(bad)
        self.assertAlmostEqual(seconds, 190.0)
        missing = {"params_settings": {}}
        self.assertIsNotNone(run_round.prepared_duration_seconds(missing)[1])
        # quantita' brian2 senza unita' 'second' disponibile: non verificabile
        class Quantity:
            units = "second"
            def __truediv__(self, other):
                return self
        self.assertIsNotNone(
            run_round.prepared_duration_seconds({"params_settings": {
                "sim_time": Quantity()}})[1])


class TestPreflightDiagnostics(unittest.TestCase):
    """Preflight fallito: job_exit + tar piccolo, senza dichiarare simulazioni."""

    @staticmethod
    def _helper_source():
        text = read("lancio_round_mirato.slurm")
        start = text.index("<<'PY'") + len("<<'PY'")
        start = text.index("\n", start) + 1  # salta `|| true` a fine riga
        end = text.index("\nPY\n", start)
        return text[start:end]

    def _run_helper(self, run, stage="unittest", message="test locali falliti"):
        source = self._helper_source()
        helper = Path(run).parent / "preflight_helper.py"
        helper.write_text(source, encoding="utf-8", newline="\n")
        return subprocess.run([sys.executable, str(helper), str(run), stage, message],
                              capture_output=True, text=True)

    def test_helper_writes_diagnostics_without_claiming_simulations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            run.mkdir()
            completed = self._run_helper(run)
            self.assertEqual(completed.returncode, 0, completed.stderr[-500:])
            status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "failed_preflight")
            self.assertIsNone(status["counts"])
            self.assertIsNone(status["figures"])
            self.assertIn("Nessuna simulazione", status["note"])
            job_exit = json.loads((run / "job_exit.json").read_text(encoding="utf-8"))
            self.assertEqual(job_exit["state"], "failed_preflight")
            self.assertNotEqual(job_exit["exit_code"], 0)
            archive = run / "round_mirato_preflight_fallito.tar.gz"
            self.assertTrue(archive.is_file())
            self.assertLess(archive.stat().st_size, 20000)
            import tarfile
            with tarfile.open(archive) as tar:
                names = tar.getnames()
            self.assertTrue(any(name.endswith("job_exit.json") for name in names))
            self.assertTrue(any(name.endswith("PREFLIGHT_FAILURE.txt") for name in names))
            self.assertFalse(any(name.endswith(".npz") for name in names))

    def test_helper_does_not_overwrite_a_finished_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            run.mkdir()
            finished = {"state": "finished", "exit_code": 0, "partial": False,
                        "archive": str(run / "round_mirato_da_condividere.tar.gz")}
            json_safe.write_json(run / "run_status.json", finished)
            before = (run / "run_status.json").read_bytes()
            completed = self._run_helper(run, stage="verifica_pacchetto",
                                        message="SHA256/LF fallito")
            self.assertEqual(completed.returncode, 0, completed.stderr[-500:])
            self.assertEqual(before, (run / "run_status.json").read_bytes())
            self.assertTrue(list(run.glob("preflight_failure_*.json")))
            self.assertFalse((run / "job_exit.json").exists())
            self.assertTrue((run / "round_mirato_preflight_fallito.tar.gz").is_file())


class TestPlanHash(unittest.TestCase):

    def test_plan_hash_ignores_the_creation_timestamp(self):
        plan = {"a": 1, "created_utc": "2026-01-01T00:00:00Z"}
        first = run_round.plan_hash(plan)
        plan["created_utc"] = "2026-12-31T00:00:00Z"
        self.assertEqual(first, run_round.plan_hash(plan))
        plan["a"] = 2
        self.assertNotEqual(first, run_round.plan_hash(plan))

if __name__ == "__main__":
    unittest.main(verbosity=2)
