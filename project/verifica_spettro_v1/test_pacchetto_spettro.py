"""Manifest, terminatori LF e proprieta dei launcher della verifica dello spettro."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import spectral_check as sc
import verifica_pacchetto

PACKAGE = Path(__file__).resolve().parent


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
        self.assertGreater(verifica_pacchetto.verify(PACKAGE), 8)


class TestLaunchers(unittest.TestCase):
    def test_shell_syntax(self):
        shell = shutil.which("bash") or shutil.which("sh")
        if shell is None:
            self.skipTest("nessuna shell bash/sh disponibile")
        for name in ("avvia_verifica_spettro.sh", "lancio_verifica_spettro.slurm"):
            completed = subprocess.run([shell, "-n", str(PACKAGE / name)],
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, name + completed.stderr[-400:])

    def test_one_job_no_training_no_simulation_no_writes_in_code(self):
        text = read("avvia_verifica_spettro.sh")
        self.assertIn('job="$(sbatch --parsable --job-name=NSF6_spettro', text)
        self.assertIn("--time=04:00:00", text)
        self.assertIn('code="$run/code_verifica_spettro_$stamp"', text)
        self.assertIn("/scratch1/fmanisi/automind_sara_test/training.zip", text.replace(
            "$base", "/scratch1/fmanisi/automind_sara_test"))
        after_copy = text[text.index('"$code/"\n'):]
        for line in after_copy.splitlines():
            self.assertNotRegex(line, r'>\s*"\$code/', line)
        for forbidden in ("run_pipeline", "nsf_training", "ppc_worker", "rm -rf",
                          "pip install", "--dependency"):
            self.assertNotIn(forbidden, text)
        job = read("lancio_verifica_spettro.slurm")
        launch = job.index('"$code/run_verifica.py"')
        self.assertLess(job.index('"$code/verifica_pacchetto.py"'), launch)
        self.assertLess(job.index("-m unittest discover"), launch)
        self.assertNotIn("set -euo pipefail", job)

    def test_criteria_are_declared_in_the_protocol(self):
        protocol = json.loads(read("PROTOCOL_VERIFICA.json"))
        self.assertEqual(protocol["criteria"], sc.CRITERIA)
        self.assertEqual(protocol["new_training"], False)
        self.assertEqual(protocol["new_simulations"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
