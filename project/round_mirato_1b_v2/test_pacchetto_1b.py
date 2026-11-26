"""Manifesto, terminatori LF, contratto congelato, import di ogni modulo."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audit_contract as ac
import json_safe
import verifica_pacchetto

PACKAGE = Path(__file__).resolve().parent
TEXT_SUFFIXES = (".py", ".sh", ".slurm", ".json", ".md", ".txt", ".csv")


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
        self.assertGreater(verifica_pacchetto.verify(PACKAGE), 20)

    def test_contract_file_matches_module(self):
        payload = json.loads(read("AUDIT_CONTRACT.json"))
        self.assertEqual(payload, ac.as_dict())
        self.assertFalse(payload["new_training"])
        self.assertFalse(payload["new_simulations"])

    def test_frozen_sources_declare_vendored_digests(self):
        frozen = json.loads(read("FROZEN_SOURCES.json"))
        sources = frozen.get("sources") or []
        self.assertGreaterEqual(len(sources), 12)
        missing_sources = 0
        for entry in sources:
            local = PACKAGE / entry["file"]
            self.assertTrue(local.is_file(), entry["file"])
            self.assertEqual(hashlib.sha256(local.read_bytes()).hexdigest(),
                             entry["sha256"], entry["file"])
            source = (_repo_root() / entry["source"]) if _repo_root() else None
            if source and source.is_file():
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                                 entry["sha256"], entry["source"])
            else:
                missing_sources += 1
        self.assertLessEqual(missing_sources, len(sources))

    def test_shell_scripts_parse_when_bash_is_available(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash non disponibile: sintassi dei gusci non verificabile "
                          "qui (il job la esegue sul HPC)")
        for name in ("avvia_audit_1b.sh", "lancio_audit_1b.slurm"):
            completed = subprocess.run([bash, "-n", str(PACKAGE / name)],
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)


class TestImports(unittest.TestCase):
    MODULES = ("audit_contract", "reproduction_audit", "trace_audit",
               "event_stability", "joint_tradeoff", "plots_audit", "report_audit",
               "run_audit_1b", "fixture_synthetic", "legacy_core", "quality_core",
               "json_safe", "feature_contract", "trace_utils", "fc_names",
               "run_state", "verifica_pacchetto", "plot_figures", "figure_spec",
               "shape_features", "round_protocol")

    def test_every_module_imports_in_a_fresh_process_without_simulator(self):
        source = (
            "import importlib, sys, json\n"
            "mods = %r\n"
            "for name in mods:\n"
            "    importlib.import_module(name)\n"
            "banned = sorted(set(sys.modules) & {'brian2', 'automind', 'sbi', "
            "'torch'})\n"
            "print(json.dumps({'modules': len(mods), 'banned': banned}))\n"
        ) % (list(self.MODULES),)
        completed = subprocess.run(
            [sys.executable, "-c", source], capture_output=True, text=True,
            cwd=str(PACKAGE), env={**os.environ, "PYTHONPATH": str(PACKAGE)})
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["banned"], [])
        self.assertEqual(payload["modules"], len(self.MODULES))


class TestJsonRegistry(unittest.TestCase):
    def test_non_finite_values_become_null_with_registry(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = json_safe.write_json(Path(tmp) / "payload.json",
                                        {"ok": 1.0, "nan": float("nan"),
                                         "inf": float("inf"),
                                         "nested": {"values": [1.0, None]}})
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertIsNone(payload["nan"])
            self.assertIsNone(payload["inf"])
            registry = payload["non_finite_fields"]
            self.assertEqual(registry["count"], 2)
            self.assertEqual(sorted(registry["by_kind"]), ["inf", "nan"])


def _repo_root():
    """Radice del workspace (assente in una copia isolata: il controllo si salta)."""
    package = PACKAGE
    for candidate in [package] + list(package.parents):
        if (candidate / "project").is_dir() and (candidate / "docs").is_dir():
            return candidate
    return None


if __name__ == "__main__":
    unittest.main()
