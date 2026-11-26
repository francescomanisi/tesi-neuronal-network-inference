"""Manifesto, terminatori LF, contratto congelato, digest vendor, import moduli."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import multiseed_protocol as mp
import verifica_pacchetto

PACKAGE = Path(__file__).resolve().parent


def package_files():
    return sorted(path for path in PACKAGE.rglob("*") if path.is_file()
                  and "__pycache__" not in path.parts and path.suffix != ".pyc")


def read(name):
    data = (PACKAGE / name).read_bytes()
    if b"\r" in data:
        raise AssertionError("CR in " + name)
    return data.decode("utf-8")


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
            self.assertEqual(hashlib.sha256(
                (PACKAGE / name).read_bytes()).hexdigest(), digest, name)
        self.assertGreater(verifica_pacchetto.verify(PACKAGE), 30)

    def test_contract_file_matches_module(self):
        payload = json.loads(read(mp.PROTOCOL_FILE))
        self.assertEqual(payload, mp.as_dict())
        self.assertFalse(payload["new_training"])
        self.assertFalse(payload["new_posterior"])
        self.assertFalse(payload["new_theta_search"])
        self.assertEqual(payload["n_tasks"], 33)
        self.assertEqual([item["task"] for item in payload["configurations"]],
                         ["pert_c05_s005_0013", "pert_c06_s010_0018",
                          "tr_row0887497"])

    def test_frozen_sources_declare_vendored_digests(self):
        frozen = json.loads(read("FROZEN_SOURCES.json"))
        sources = frozen.get("sources") or []
        self.assertGreaterEqual(len(sources), 20)
        root = _repo_root()
        for entry in sources:
            local = PACKAGE / entry["file"]
            self.assertTrue(local.is_file(), entry["file"])
            self.assertEqual(hashlib.sha256(local.read_bytes()).hexdigest(),
                             entry["sha256"], entry["file"])
            if root is not None:
                source = root / entry["source"]
                self.assertTrue(source.is_file(), entry["source"])
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                                 entry["sha256"], entry["source"])

    def test_bash_syntax_when_bash_is_available(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash non disponibile: sintassi dei gusci non verificabile")
        for name in ("avvia_verifica_multiseed.sh", "riprendi_verifica_multiseed.sh",
                     "lancio_verifica_multiseed.slurm"):
            completed = subprocess.run([bash, "-n", str(PACKAGE / name)],
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)


class TestImports(unittest.TestCase):
    MODULES = ("multiseed_protocol", "config_selection", "seed_plan", "dry_plan",
               "multiseed_analysis", "plots_multiseed", "report_multiseed",
               "run_multiseed", "fixture_synthetic", "legacy_core", "quality_core",
               "json_safe", "feature_contract", "trace_utils", "fc_names",
               "run_state", "verifica_pacchetto", "plot_figures", "figure_spec",
               "shape_features", "round_protocol", "audit_contract", "trace_audit",
               "event_stability", "joint_tradeoff")

    def test_every_module_imports_without_simulator(self):
        source = (
            "import importlib, json\n"
            "mods = %r\n"
            "for name in mods:\n"
            "    importlib.import_module(name)\n"
            "import sys\n"
            "banned = sorted(set(sys.modules) & {'brian2', 'automind', 'sbi', "
            "'torch', 'matplotlib'})\n"
            "print(json.dumps({'modules': len(mods), 'banned': banned}))\n"
        ) % (list(self.MODULES),)
        completed = subprocess.run(
            [sys.executable, "-c", source], capture_output=True, text=True,
            cwd=str(PACKAGE), env={**os.environ, "PYTHONPATH": str(PACKAGE)})
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["banned"], [])
        self.assertEqual(payload["modules"], len(self.MODULES))


def _repo_root():
    package = PACKAGE
    for candidate in [package] + list(package.parents):
        if (candidate / "project").is_dir() and (candidate / "docs").is_dir():
            return candidate
    return None


if __name__ == "__main__":
    unittest.main()
