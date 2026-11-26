"""Manifest, terminatori LF e proprieta dei launcher dell'esplorazione."""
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
PRIOR_SHA = "a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"


def read(name):
    data = (PACKAGE / name).read_bytes()
    if b"\r" in data:
        raise AssertionError("CR in " + name)
    return data.decode("utf-8")


class TestManifest(unittest.TestCase):
    def test_every_file_uses_lf_and_ends_with_newline(self):
        bad = [p.name for p in PACKAGE.iterdir() if p.is_file() and (
            b"\r" in p.read_bytes() or not p.read_bytes().endswith(b"\n"))]
        self.assertEqual(bad, [])

    def test_manifest_covers_exactly_the_package_files(self):
        listed = dict(reversed(line.split("  ", 1)) for line in
                      read("SHA256SUMS").splitlines() if line.strip())
        on_disk = sorted(p.name for p in PACKAGE.iterdir()
                         if p.is_file() and p.name != "SHA256SUMS")
        self.assertEqual(sorted(listed), on_disk)
        for name, digest in listed.items():
            self.assertEqual(hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest(),
                             digest, name)
        self.assertGreater(verifica_pacchetto.verify(PACKAGE), 20)


class TestEveryModuleImports(unittest.TestCase):
    """Ogni modulo del pacchetto deve importarsi con le sole dipendenze presenti.

    Nel primo lancio (job 144157) `timeout_guard` importava `run_state`, che non era
    stato copiato: i test usavano un simulatore finto e non lo importavano mai, e
    il job si e fermato all'inizio della parte 2.
    """

    def test_every_module_imports(self):
        import importlib
        failures = {}
        for path in sorted(PACKAGE.glob("*.py")):
            if path.stem.startswith("test_"):
                continue
            try:
                importlib.import_module(path.stem)
            except ModuleNotFoundError as exc:
                failures[path.name] = str(exc)
        self.assertEqual(failures, {})


class TestLaunchers(unittest.TestCase):
    def test_shell_syntax(self):
        shell = shutil.which("bash") or shutil.which("sh")
        if shell is None:
            self.skipTest("nessuna shell bash/sh disponibile")
        for name in ("avvia_esplorazione.sh", "lancio_esplorazione.slurm"):
            completed = subprocess.run([shell, "-n", str(PACKAGE / name)],
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, name + completed.stderr[-400:])

    def test_one_job_known_inputs_no_training_no_writes_in_code(self):
        text = read("avvia_esplorazione.sh")
        self.assertIn('job="$(sbatch --parsable --job-name=NSF6_morfologia', text)
        self.assertEqual(text.count('job="$(sbatch'), 1)
        self.assertIn(PRIOR_SHA, text)
        self.assertIn("5065886_MK1_params_dict_analysis_updated.pickle", text)
        self.assertIn('code="$run/code_esplorazione_$stamp"', text)
        after_copy = text[text.index('"$code/"\n'):]
        for line in after_copy.splitlines():
            self.assertNotRegex(line, r'>\s*"\$code/', line)
        for forbidden in ("run_pipeline", "nsf_training", "rm -rf", "pip install",
                          "--dependency", "5065886_posterior.pickle"):
            self.assertNotIn(forbidden, text)
        job = read("lancio_esplorazione.slurm")
        launch = job.index('"$code/run_esplorazione.py"')
        self.assertLess(job.index('"$code/verifica_pacchetto.py"'), launch)
        self.assertLess(job.index("-m unittest discover"), launch)
        self.assertIn("--n-all 30 --n-morph 10", job)
        self.assertNotIn("set -euo pipefail", job)

    def test_protocol_declares_no_training(self):
        protocol = json.loads(read("PROTOCOL_ESPLORAZIONE.json"))
        self.assertFalse(protocol["new_training"])
        self.assertIn("canali64", protocol["part_1_measurement"]["variants"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
