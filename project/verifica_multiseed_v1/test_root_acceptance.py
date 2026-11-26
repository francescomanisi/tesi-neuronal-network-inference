import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import run_multiseed as rm


class OriginalSettings(unittest.TestCase):
    def test_original_params_match_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            params = root / "params.pickle"
            params.write_bytes(b"original-settings")
            with self.assertRaises(RuntimeError):
                rm.verify_original_params(root, params)
            (root / "resume_fingerprint.json").write_text(json.dumps({
                "params": {"sha256": hashlib.sha256(params.read_bytes()).hexdigest()}}))
            self.assertTrue(rm.verify_original_params(root, params)["match"])
            params.write_bytes(b"changed-settings")
            with self.assertRaises(RuntimeError):
                rm.verify_original_params(root, params)

    def test_retry_preserves_previous_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task = root / "tasks" / "test"
            task.mkdir(parents=True)
            (task / "rate_trace.npz").write_bytes(b"partial-trace")
            entries = rm.archive_previous_attempts([{"task": "test"}], root / "tasks", root)
            self.assertFalse((task / "rate_trace.npz").exists())
            self.assertEqual((Path(entries[0]["archive"]) / "rate_trace.npz").read_bytes(),
                             b"partial-trace")


if __name__ == "__main__":
    unittest.main()
