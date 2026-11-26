"""Manifest, terminatori LF, sintassi delle shell e proprieta dei launcher."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import verifica_pacchetto

PACKAGE = Path(__file__).resolve().parent
LAUNCHER = PACKAGE / "avvia_nsf_ricostruzione.sh"
TRAIN_SLURM = PACKAGE / "lancio_train_nsf.slurm"
PPC_SLURM = PACKAGE / "lancio_ppc_nsf.slurm"
BASE = "/scratch1/fmanisi/automind_sara_test"
PRIOR_SHA = "a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
POSTERIOR_SHA = "021f355a23ffec7631f782ba30f4642d273dd66c6af0f19749526e696902277d"


def find_shell():
    override = os.environ.get("NSF_SH") or os.environ.get("POSTERIOR_SH")
    if override and Path(override).is_file():
        return override
    for name in ("bash", "sh"):
        found = shutil.which(name)
        if found:
            return found
    base = Path(sys.executable).resolve()
    candidates = []
    for index in (2, 3, 4):
        try:
            candidates.append(base.parents[index] / "native" / "git" / "usr" / "bin")
        except IndexError:
            continue
    candidates.append(Path(r"C:\Program Files\Git\usr\bin"))
    for root in candidates:
        for name in ("sh.exe", "bash.exe"):
            candidate = root / name
            if candidate.is_file():
                return str(candidate)
    return None


def read_text(path):
    data = Path(path).read_bytes()
    if b"\r" in data:
        raise AssertionError("CRLF/CR in " + Path(path).name)
    return data.decode("utf-8")


class TestLineEndings(unittest.TestCase):
    def test_every_package_file_uses_lf_and_has_a_final_newline(self):
        offenders = []
        for path in sorted(PACKAGE.iterdir()):
            if not path.is_file():
                continue
            data = path.read_bytes()
            if b"\r" in data:
                offenders.append(path.name + " (CR)")
            elif data and not data.endswith(b"\n"):
                offenders.append(path.name + " (nessun newline finale)")
        self.assertEqual(offenders, [])


class TestManifest(unittest.TestCase):
    def test_sha256sums_covers_exactly_the_package_files(self):
        listed = {}
        for line in read_text(PACKAGE / "SHA256SUMS").splitlines():
            if not line.strip():
                continue
            digest, name = line.split("  ", 1)
            listed[name] = digest
        on_disk = sorted(path.name for path in PACKAGE.iterdir()
                         if path.is_file() and path.name != "SHA256SUMS")
        self.assertEqual(sorted(listed), on_disk)
        for name, digest in listed.items():
            observed = hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
            self.assertEqual(observed, digest, name)

    def test_manifest_verifier_accepts_the_package(self):
        self.assertGreater(verifica_pacchetto.verify(PACKAGE), 20)

    def test_manifest_verifier_rejects_a_changed_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = root / "file.txt"
            payload.write_text("original\n", encoding="utf-8", newline="\n")
            (root / "SHA256SUMS").write_text(
                hashlib.sha256(payload.read_bytes()).hexdigest() + "  file.txt\n",
                encoding="utf-8", newline="\n")
            verifica_pacchetto.verify(root)
            payload.write_text("changed\n", encoding="utf-8", newline="\n")
            with self.assertRaises(ValueError):
                verifica_pacchetto.verify(root)


class TestShellSyntax(unittest.TestCase):
    def test_scripts_pass_a_real_shell_syntax_check(self):
        shell = find_shell()
        if shell is None:
            self.skipTest("nessuna shell bash/sh disponibile per il controllo di sintassi")
        for path in (LAUNCHER, TRAIN_SLURM, PPC_SLURM):
            with self.subTest(script=path.name):
                completed = subprocess.run([shell, "-n", str(path)],
                                           capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0,
                                 path.name + ": " + completed.stderr[-500:])


class TestLauncher(unittest.TestCase):
    def test_known_paths_and_hashes_are_used(self):
        text = read_text(LAUNCHER)
        self.assertIn("base=" + BASE + "\n", text)
        self.assertIn('prior="$base/demo2_data/5065886_prior.pickle"', text)
        self.assertIn('posterior="$base/demo2_data/5065886_posterior.pickle"', text)
        self.assertIn('params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"',
                      text)
        self.assertIn(PRIOR_SHA, text)
        self.assertIn(POSTERIOR_SHA, text)
        contract = json.loads((PACKAGE / "PRIOR_CONTRACT.json").read_text(encoding="utf-8"))
        self.assertEqual(contract["path"], BASE + "/demo2_data/5065886_prior.pickle")

    def test_launcher_creates_a_fresh_run_and_never_trains_on_the_login_node(self):
        text = read_text(LAUNCHER)
        self.assertIn("mktemp -d", text)
        self.assertIn('mkdir -- "$run/code"', text)
        for forbidden in ("run_pipeline_fase1.py", "run_pipeline_ppc.py",
                          "nsf_training.train"):
            self.assertNotIn(forbidden, text)

    def test_two_chained_jobs_are_submitted_with_the_declared_resources(self):
        text = read_text(LAUNCHER)
        self.assertIn('job_train="$(sbatch --parsable', text)
        self.assertIn('job_ppc="$(sbatch --parsable', text)
        self.assertIn("--dependency=afterok:\"$job_train\"", text)
        for needle in ("--signal=B:USR1@900", "--time=12:00:00", "--partition=ulow",
                       "--cpus-per-task=8", "--mem=40G", "LAUNCH_COMMAND.txt",
                       "submission.json"):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)

    def test_launcher_runs_the_login_node_preflight(self):
        text = read_text(LAUNCHER)
        self.assertIn("verifica_pacchetto.py", text)
        self.assertIn("preflight_nsf.py", text)
        self.assertLess(text.index("preflight_nsf.py"), text.index("sbatch --parsable"))


class TestSlurmScripts(unittest.TestCase):
    def test_train_job_has_traps_wait_and_a_single_finalizer(self):
        text = read_text(TRAIN_SLURM)
        for needle in ("trap finalize EXIT", "trap on_advance USR1",
                       "trap on_terminate TERM INT", "finalize_run.py",
                       'wait "$child"', 'kill -0 "$child"', "set +e",
                       "pipeline_rc.txt", "pipeline_pid", 'rc="$staged_rc"'):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)
        self.assertNotIn("set -euo pipefail", text)
        self.assertIn('if [ -z "${SLURM_JOB_ID:-}" ]; then', text)

    def test_train_job_fails_fast_and_order_is_verification_then_tests_then_pipeline(self):
        text = read_text(TRAIN_SLURM)
        for needle in ("fail_prereq", "--fail", "SLURM_JOB_ID assente",
                       'if ! source "$project/env_automind/bin/activate"',
                       'if ! mkdir -p -- "$MPLCONFIGDIR"',
                       'if ! "$python_bin" "$run/code/verifica_pacchetto.py"',
                       'if ! "$python_bin" -m unittest discover'):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)
        self.assertLess(text.index("verifica_pacchetto.py"), text.index("run_pipeline_fase1.py"))
        self.assertLess(text.index("-m unittest discover"), text.index("run_pipeline_fase1.py"))

    def test_train_job_passes_the_frozen_protocol_parameters(self):
        text = read_text(TRAIN_SLURM)
        for needle in ("--seed 2026093001", "--draw-seed 2026093002",
                       "--analysis-seed 2026093003", "--sample-count 20",
                       "--batch-size 256", "--learning-rate 5e-4", "--max-epochs 200",
                       "--patience 30", "--snapshot-every 5", "--threads 8",
                       "--selftest-epochs 2", "--selftest-patience 2",
                       "--selftest-walltime 900", "--export-walltime 900",
                       "--report-reserve 900", "--stage-min-seconds 60"):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)

    def test_ppc_job_uses_its_own_exit_file_and_no_reconciliation(self):
        text = read_text(PPC_SLURM)
        self.assertIn("ppc/job_exit_ppc.json", text)
        self.assertIn("--no-reconcile", text)
        for needle in ("--n-circuits 20", "--sim-seeds 2026093011,2026093012,2026093013",
                       "--per-sim-walltime 3000", "samples/controllo_ufficiale",
                       "samples/nsf6_ricostruito"):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)

    def test_scripts_never_touch_the_official_posterior_or_the_environment(self):
        joined = "\n".join(read_text(path) for path in (LAUNCHER, TRAIN_SLURM, PPC_SLURM))
        self.assertNotIn("rm -rf", joined)
        self.assertNotIn("pip install", joined)
        self.assertNotIn("sbatch --wrap", joined)
        for line in joined.splitlines():
            self.assertNotIn("> /scratch1/fmanisi/tesi_automind", line)
            self.assertNotIn("> \"$posterior\"", line)


class TestProtocol(unittest.TestCase):
    def test_protocol_records_both_arms_and_the_departures(self):
        protocol = json.loads((PACKAGE / "PROTOCOL.json").read_text(encoding="utf-8"))
        self.assertEqual(set(protocol["arms"]), {"controllo_ufficiale",
                                                 "nsf6_ricostruito"})
        self.assertFalse(protocol["arms"]["controllo_ufficiale"]["trained_here"])
        self.assertTrue(protocol["arms"]["nsf6_ricostruito"]["fresh_training"])
        self.assertFalse(
            protocol["arms"]["nsf6_ricostruito"]["fine_tuning_of_official_weights"])
        self.assertEqual(protocol["ppc"]["design"],
                         "20 circuiti x 3 semi x 2 rami = 120 simulazioni")
        self.assertEqual(protocol["seeds"]["training"], 2026093001)
        self.assertEqual(protocol["seeds"]["posterior_draw"], 2026093002)
        self.assertEqual(protocol["seeds"]["analysis"], 2026093003)
        self.assertEqual(protocol["seeds"]["simulation"],
                         [2026093011, 2026093012, 2026093013])
        self.assertTrue(protocol["seeds"]["separate_sampling_and_simulation_seeds"])
        changes = protocol["target"]["analysis_modifications"]
        self.assertEqual(len(changes), 2)
        self.assertIn("analysis_window resa esplicita [5.1, 200.1]", changes[0])
        self.assertIn("do_pca=False", changes[1])


class TestLaunchCopyPaths(unittest.TestCase):
    """I percorsi copiati/richiamati dai launcher devono esistere nel pacchetto."""

    REQUIRED = ("verifica_pacchetto.py", "preflight_nsf.py", "run_pipeline_fase1.py",
                "run_pipeline_ppc.py", "finalize_run.py", "run_state.py",
                "report_nsf.py", "feature_contract.py", "selftest_nsf.py",
                "dataset_stage.py", "target_recompute.py", "nsf_training.py",
                "sample_export.py", "control_export.py", "ppc_run.py", "ppc_worker.py",
                "plot_figures.py", "figure_spec.py", "timeout_guard.py",
                "pool_runner.py", "quality_core.py", "legacy_core.py", "table_io.py",
                "prior_guard.py", "official_control.py", "sbi_env.py", "nsf_builder.py",
                "trace_utils.py", "ARCHIVES.json", "PRIOR_CONTRACT.json",
                "PROTOCOL.json", "README.md", "SHA256SUMS",
                "lancio_train_nsf.slurm", "lancio_ppc_nsf.slurm",
                "avvia_nsf_ricostruzione.sh")

    def test_every_referenced_file_is_present(self):
        missing = [name for name in self.REQUIRED if not (PACKAGE / name).is_file()]
        self.assertEqual(missing, [])

    def test_the_launcher_copies_every_deliverable(self):
        text = read_text(LAUNCHER)
        self.assertIn('"$package_dir"/*.py', text)
        self.assertIn('"$package_dir"/*.slurm', text)
        self.assertIn('"$package_dir"/SHA256SUMS', text)
        self.assertIn("run_pipeline_fase1.py", read_text(TRAIN_SLURM))
        self.assertIn("run_pipeline_ppc.py", read_text(PPC_SLURM))
        self.assertIn("ppc_worker.py",
                      read_text(PACKAGE / "ppc_run.py"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
