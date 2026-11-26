"""Verifiche statiche dei launcher e del manifest del pacchetto.

`bash` non e' installato nell'ambiente di preparazione: gli script non possono
essere eseguiti ne' controllati con `bash -n`. Questi test coprono le proprieta'
strutturali che hanno causato il fallimento del job 143342:

- terminatori LF su tutto il pacchetto (nessun CRLF da copia Windows);
- segnale di anticipo Slurm richiesto al job;
- trap su EXIT/USR1/TERM e attesa del figlio (niente `set -e` che salta il
  finalizzatore con un `wait` nonzero);
- un solo finalizzatore che riconcilia l'exit code;
- base e prior noti e hash del prior preso dal contratto.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PACKAGE = Path(__file__).parent
LAUNCHER = PACKAGE / "avvia_posterior_morfologico.sh"
SLURM = PACKAGE / "lancio_posterior_morfologico.slurm"
PPC_LAUNCHER = PACKAGE / "avvia_ppc_morfologico.sh"
PPC_SLURM = PACKAGE / "lancio_ppc_morfologico.slurm"

BASE = "/scratch1/fmanisi/automind_sara_test"

# Gli script PPC sono byte-identici al v1: hash dalla SHA256SUMS del pacchetto v1.
V1_PPC_HASHES = {
    "avvia_ppc_morfologico.sh":
        "c6da4523f22e127f17243052c5b1a54d16e19b0e36ce8bf377d9c6e8ea038fc7",
    "lancio_ppc_morfologico.slurm":
        "e5e79db03886e4b8dd725b0077e038ed269d99a0e5a0ead7cf7d680b6eb427bb",
}


def find_shell():
    """bash/sh disponibile: env POSTERIOR_SH, PATH, oppure accanto a git."""
    override = os.environ.get("POSTERIOR_SH")
    if override:
        return override if Path(override).is_file() else None
    for name in ("bash", "sh"):
        found = shutil.which(name)
        if found:
            return found
    git = shutil.which("git")
    candidates = []
    if git:
        resolved = Path(git).resolve()
        candidates.append(resolved.parent)
        candidates.append(resolved.parent.parent)
    candidates.append(Path(r"C:\Program Files\Git"))
    for root in candidates:
        for relative in ("bin/bash.exe", "usr/bin/bash.exe", "usr/bin/sh.exe"):
            candidate = root / relative
            if candidate.is_file():
                return str(candidate)
    return None


def read_lf(path):
    """Legge un file di testo rifiutando qualunque CR (obbligo LF)."""
    data = Path(path).read_bytes()
    if b"\r" in data:
        raise AssertionError("Terminatori CRLF/CR in " + Path(path).name)
    return data.decode("utf-8")


class TestPackageLineEndings(unittest.TestCase):
    def test_every_package_file_uses_lf(self):
        offenders = []
        for path in sorted(PACKAGE.iterdir()):
            if not path.is_file():
                continue
            if b"\r" in path.read_bytes():
                offenders.append(path.name)
        self.assertEqual(offenders, [], "file con CRLF/CR nel pacchetto")

    def test_scripts_end_with_newline(self):
        for path in (LAUNCHER, SLURM, PPC_LAUNCHER, PPC_SLURM):
            with self.subTest(script=path.name):
                data = path.read_bytes()
                self.assertTrue(data.endswith(b"\n"))
                self.assertNotIn(b"\r", data)


class TestLauncher(unittest.TestCase):
    def test_known_base_and_prior_are_used(self):
        text = read_lf(LAUNCHER)
        contract = json.loads((PACKAGE / "PRIOR_CONTRACT.json").read_text(encoding="utf-8"))
        self.assertIn("base=" + BASE + "\n", text)
        self.assertIn('prior="$base/demo2_data/5065886_prior.pickle"', text)
        self.assertIn(contract["sha256"], text)
        self.assertEqual(contract["path"], BASE + "/demo2_data/5065886_prior.pickle")

    def test_launcher_creates_a_fresh_run_directory(self):
        text = read_lf(LAUNCHER)
        self.assertIn("mktemp -d", text)
        self.assertIn("mkdir -- \"$run/code\"", text)
        self.assertNotIn("run_pipeline.py", text,
                         "il nodo di login non deve eseguire il pipeline")

    def test_launcher_requests_the_advance_signal(self):
        text = read_lf(LAUNCHER)
        self.assertIn("--signal=B:USR1@900", text)
        self.assertIn("--time=06:00:00", text)
        self.assertIn("--partition=ulow", text)
        self.assertIn("--cpus-per-task=2", text)
        self.assertIn("--mem=16G", text)
        self.assertIn("LAUNCH_COMMAND.txt", text)

class TestPpcScriptsUnchanged(unittest.TestCase):
    """Il ciclo di vita del PPC non e' parte di questa riparazione: script v1."""

    def test_ppc_scripts_are_byte_identical_to_v1(self):
        for name, expected in V1_PPC_HASHES.items():
            with self.subTest(script=name):
                observed = hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
                self.assertEqual(observed, expected,
                                 name + " non e' identico al v1: il PPC non e' corretto")

    def test_no_v2_finalizer_claims_are_made_for_ppc(self):
        for name in V1_PPC_HASHES:
            text = read_lf(PACKAGE / name)
            with self.subTest(script=name):
                self.assertNotIn("finalize_run.py", text)
                self.assertNotIn("pipeline_rc.txt", text)


class TestSlurmScripts(unittest.TestCase):
    def test_main_job_has_traps_wait_and_single_finalizer(self):
        text = read_lf(SLURM)
        for needle in ("trap on_advance USR1", "trap on_terminate TERM INT",
                       "trap finalize EXIT", "finalize_run.py",
                       "wait \"$child\"", "kill -0 \"$child\"",
                       "set +e", "pipeline_rc.txt", "pipeline_pid",
                       "rc=\"$staged_rc\""):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)
        self.assertNotIn("set -euo pipefail", text,
                         "`set -e` salterebbe il finalizzatore con un `wait` nonzero")
        self.assertIn("if [ -z \"${SLURM_JOB_ID:-}\" ]; then", text)

    def test_main_job_fails_fast_on_every_prerequisite(self):
        text = read_lf(SLURM)
        for needle in ("fail_prereq", "--fail", "SLURM_JOB_ID assente",
                       "if ! source \"$project/env_automind/bin/activate\"",
                       "if ! mkdir -p -- \"$MPLCONFIGDIR\"",
                       "if ! \"$python_bin\" \"$run/code/verifica_pacchetto.py\"",
                       "if ! \"$python_bin\" -m unittest discover"):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)
        self.assertLess(text.index("verifica_pacchetto.py"),
                        text.index("run_pipeline.py"),
                        "la verifica integrita deve precedere il pipeline")
        self.assertLess(text.index("-m unittest discover"),
                        text.index("run_pipeline.py"),
                        "i test locali devono precedere il pipeline")

    def test_main_job_passes_bounded_timeouts(self):
        text = read_lf(SLURM)
        for needle in ("--selftest-walltime 300", "--export-walltime 600",
                       "--report-reserve 900", "--stage-min-seconds 60",
                       "--proper-subset 0", "--sample-count 2000",
                       "--chunk-epochs 20", "--max-rounds 10",
                       "--early-stopping-patience 3", "--batch-size 256",
                       "--score-chunk 4096", "--threads 2", "--device cpu",
                       "--density-estimator maf"):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)

    def test_main_job_verifies_package_and_runs_tests(self):
        text = read_lf(SLURM)
        self.assertIn("verifica_pacchetto.py", text)
        self.assertIn("unittest discover", text)

    def test_scripts_do_not_touch_the_official_posterior(self):
        joined = "\n".join(read_lf(path) for path in
                           (LAUNCHER, SLURM, PPC_LAUNCHER, PPC_SLURM))
        self.assertNotIn("rm -rf", joined)
        self.assertNotIn("sbatch --wrap", joined)
        for line in joined.splitlines():
            self.assertNotIn("> /scratch1/fmanisi/tesi_automind", line)


class TestShellSyntax(unittest.TestCase):
    """Controllo di sintassi con una shell vera (`sh -n`), non solo per lettura."""

    def test_scripts_pass_shell_syntax_check(self):
        shell = find_shell()
        if shell is None:
            self.skipTest("nessuna shell bash/sh disponibile per il controllo di sintassi")
        for path in (LAUNCHER, SLURM, PPC_LAUNCHER, PPC_SLURM):
            with self.subTest(script=path.name):
                completed = subprocess.run([shell, "-n", str(path)],
                                           capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0,
                                 path.name + ": " + completed.stderr[-500:])


class TestManifest(unittest.TestCase):
    def test_sha256sums_covers_exactly_the_package_files(self):
        listed = {}
        for line in (PACKAGE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split("  ", 1)
            listed[name] = digest
        on_disk = sorted(path.name for path in PACKAGE.iterdir()
                         if path.is_file() and path.name != "SHA256SUMS")
        self.assertEqual(sorted(listed), on_disk,
                         "SHA256SUMS non corrisponde ai file presenti")
        for name, digest in listed.items():
            observed = hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
            self.assertEqual(observed, digest, name)

    def test_every_listed_file_is_text_with_lf(self):
        for line in (PACKAGE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            _, name = line.split("  ", 1)
            read_lf(PACKAGE / name)


if __name__ == "__main__":
    unittest.main()
