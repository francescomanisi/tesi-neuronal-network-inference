#!/usr/bin/env python3
"""Test del pacchetto: manifest, LF, hash byte per byte degli helper congelati, ZIP."""
import hashlib
import json
from pathlib import Path
import unittest
import zipfile

import make_package
import shell_lint
import testsupport
import verifica_pacchetto

PROJECT = Path(__file__).resolve().parent


class FrozenSourcesTest(unittest.TestCase):
    """Gli helper copiati devono essere identici alla sorgente: nessuna deriva."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((PROJECT / "FROZEN_SOURCES.json").read_text(
            encoding="utf-8"))

    def test_every_copied_helper_matches_its_recorded_hash(self):
        for name, entry in sorted(self.manifest["copied_verbatim"].items()):
            path = PROJECT / name
            self.assertTrue(path.is_file(), name + " assente dal pacchetto")
            observed = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(observed, entry["sha256"],
                             name + " diverso dalla sorgente congelata")

    def test_adapted_sources_record_a_hash_and_a_reason(self):
        for name, entry in sorted(self.manifest["adapted"].items()):
            self.assertIn("sha256_of_source", entry, name)
            self.assertIn("adaptation", entry, name)
            self.assertGreater(len(entry["adaptation"]), 20)

    def test_new_files_are_declared(self):
        declared = set(self.manifest["new_in_this_package"])
        for name in ("mk1_backend.py", "cohort.py", "support_gate.py",
                     "direct_training.py", "selftest_hpc.py"):
            self.assertIn(name, declared)


class ManifestTest(unittest.TestCase):
    def test_manifest_covers_every_package_file(self):
        rows = []
        for line in (PROJECT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split("  ", 1)
            rows.append((digest, name))
        listed = {name for _digest, name in rows}
        expected = {path.as_posix() for path in make_package.package_files(PROJECT)}
        self.assertEqual(listed, expected,
                         "SHA256SUMS non elenca esattamente i file del pacchetto")
        for digest, name in rows:
            observed = hashlib.sha256((PROJECT / name).read_bytes()).hexdigest()
            self.assertEqual(observed, digest, name + " non corrisponde al manifest")

    def test_verifica_pacchetto_accepts_the_package(self):
        checked = verifica_pacchetto.verify(PROJECT)
        self.assertGreater(checked, 20)

    def test_text_files_use_lf_and_final_newline(self):
        for relative in make_package.package_files(PROJECT):
            path = PROJECT / relative
            if path.suffix.lower() in make_package.TEXT_SUFFIXES or path.suffix == "":
                make_package.check_text(path)

    def test_zip_is_buildable_and_contains_the_manifest(self):
        root = testsupport.temporary_directory()
        try:
            archive = make_package.build_zip(PROJECT, root / "pilota.zip")
            self.assertTrue(archive.is_file())
            with zipfile.ZipFile(archive) as handle:
                names = handle.namelist()
            self.assertIn("SHA256SUMS", names)
            self.assertIn("run_pipeline_pilota.py", names)
            self.assertEqual([name for name in names if name.endswith("/")], [])
        finally:
            testsupport.cleanup(root)

    def test_shell_scripts_pass_the_structural_lint(self):
        report = shell_lint.lint_package(PROJECT)
        self.assertIn("avvia_pilota_v42.sh", report)
        self.assertIn("lancio_pilota_v42.slurm", report)
        self.assertIn("traps", report["lancio_pilota_v42.slurm"]["checks"])

    def test_lint_refuses_a_crlf_or_a_destructive_script(self):
        root = testsupport.temporary_directory()
        try:
            broken = root / "broken.sh"
            broken.write_bytes(b"set -euo pipefail\nrm -rf /tmp/x\n")
            with self.assertRaises(shell_lint.ShellLintError):
                shell_lint.lint_file(broken, require_traps=False)
            crlf = root / "crlf.sh"
            crlf.write_bytes(b"set -euo pipefail\r\necho ok\r\n")
            with self.assertRaises(shell_lint.ShellLintError):
                shell_lint.lint_file(crlf, require_traps=False)
        finally:
            testsupport.cleanup(root)

    def test_lint_detects_unbalanced_blocks(self):
        with self.assertRaises(shell_lint.ShellLintError):
            shell_lint.lint_text("set -euo pipefail\nif true; then\necho x\n",
                                 name="unbalanced.sh", require_traps=False)

    def test_lint_detects_bare_test_and_under_errexit(self):
        script = ("set -euo pipefail\n"
                  "args=()\n"
                  '[ -n "$maybe" ] && args+=(--x)\n')
        with self.assertRaises(shell_lint.ShellLintError):
            shell_lint.lint_text(script, name="errexit.sh", require_traps=False)
        safe = ('set -euo pipefail\n'
                'if [ -n "$maybe" ]; then\n'
                "  args+=(--x)\n"
                "fi\n")
        report = shell_lint.lint_text(safe, name="safe.sh", require_traps=False)
        self.assertIn("pipefail", report["checks"])


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads((PROJECT / "PROTOCOL_PILOTA.json").read_text(
            encoding="utf-8"))

    def test_frozen_scientific_choices(self):
        protocol = self.protocol
        self.assertEqual(protocol["cohort"]["rows"], 1024)
        self.assertEqual(protocol["cohort"]["reuse_rows"], 320)
        self.assertEqual(protocol["cohort"]["selection_seed"], 20261015)
        self.assertEqual(protocol["real_inputs"]["primary_block_index"], 4)
        self.assertEqual(protocol["real_inputs"]["primary_window_s"], [800.4, 1000.5])
        self.assertEqual(protocol["real_inputs"]["priority_order"],
                         ["UTSA05 (baseline)", "UTSA06 (CGP)", "UTSA00 (Bic)"])
        self.assertEqual(protocol["training"]["seeds"], [202610171, 202610172])
        self.assertEqual(protocol["sampling"]["n_samples"], 1000)
        self.assertEqual(protocol["sampling"]["max_proposals"], 1000000)
        self.assertFalse(protocol["sampling"]["clipping"])
        self.assertEqual(protocol["ppc"]["draws_per_condition"], 4)
        self.assertIn("48", protocol["ppc"]["design"])
        self.assertEqual(protocol["resources"]["software_deadline_h"], 11.5)
        self.assertEqual(protocol["resources"]["memory"], "48G")

    def test_no_transfer_claim_is_declared(self):
        joined = " ".join(self.protocol["not_claimed"])
        self.assertIn("blocchi indipendenti", joined)
        self.assertIn("non si trasferisce automaticamente", joined)

    def test_calibration_caveat_is_in_real_inputs(self):
        self.assertIn("intera registrazione",
                      self.protocol["real_inputs"]["calibration_caveat"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
