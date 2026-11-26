import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import combined

class CombinedTests(unittest.TestCase):
    def test_control_failure_does_not_prevent_march_and_is_reported(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            out=Path(td)
            def march(roots,dev,dest):
                (dest/combined.run.BLIND_DIR).mkdir()
                combined.write(dest/'run_status.json',{'state':'complete','processed':12,'windows':20})
                return 0
            with patch.object(combined.check_cached,'analyze',side_effect=ValueError('Changed cached inputs')),patch.object(combined.run,'analyze',side_effect=march) as m:
                self.assertEqual(combined.analyze('cache','dev',['march.zip'],out),3)
                self.assertEqual(m.call_count,1)
            self.assertEqual(json.loads((out/'failures.json').read_text())[0]['phase'],'crt')
            self.assertEqual(json.loads((out/'run_status.json').read_text())['state'],'partial_or_failed')
    def test_archive_excludes_raw_at_any_depth_and_contains_status(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            out=Path(td);(out/'MARCH2025'/'estratti').mkdir(parents=True)
            (out/'MARCH2025'/'estratti'/'raw.txt').write_text('spikes')
            combined.write(out/'job_exit.json',{'exit_code':3})
            combined.archive(out)
            with tarfile.open(out/combined.ARCHIVE) as tar: names=tar.getnames()
            self.assertEqual(names,['job_exit.json'])
    def test_detector_unchanged_from_frozen_release(self):
        here=Path(__file__).parent
        manifest=json.loads((here/'FROZEN_SOURCES.json').read_text())
        for name,sha in manifest.items():
            self.assertEqual(combined.digest(here/name),sha)

if __name__=='__main__': unittest.main()
