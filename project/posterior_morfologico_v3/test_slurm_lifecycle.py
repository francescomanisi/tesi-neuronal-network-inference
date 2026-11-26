"""Ciclo di vita reale del launcher Slurm, eseguito con una shell vera.

Il job 143342 e' stato cancellato per timeout durante il selftest e il suo
exit JSON era incoerente. Questi test coprono inoltre i prerequisiti e i codici
di uscita durante i segnali. Qui il VERO `lancio_posterior_morfologico.slurm`
viene eseguito con una shell reale (bash/sh) e stub per verifica, test e pipeline:

- un prerequisito fallito (verifica integrita o test locali) NON avvia il pipeline
  e lascia `failed_prerequisites` con exit code nonzero;
- un percorso felice esce 0 e scrive `pipeline_rc.txt` con il codice reale;
- un segnale (USR1 e poi TERM) non puo mai produrre un exit 0 con stato incompleto.

Senza shell disponibile i test sono saltati in modo esplicito.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_launch_scripts as shell_helpers  # noqa: E402

PACKAGE = Path(__file__).parent
SLURM = PACKAGE / "lancio_posterior_morfologico.slurm"
FINALIZER_FILES = ("finalize_run.py", "run_state.py", "report_posterior.py")

VERIFY_OK = "import sys\nprint('stub verifica ok')\nsys.exit(0)\n"
VERIFY_FAIL = "import sys\nprint('stub verifica FALLITA', file=sys.stderr)\nsys.exit(3)\n"
TEST_OK = ("import unittest\n\n\nclass T(unittest.TestCase):\n"
           "    def test_ok(self):\n        self.assertTrue(True)\n\n\n"
           "if __name__ == '__main__':\n    unittest.main()\n")
TEST_FAIL = ("import unittest\n\n\nclass T(unittest.TestCase):\n"
             "    def test_ko(self):\n        self.assertTrue(False)\n\n\n"
             "if __name__ == '__main__':\n    unittest.main()\n")
PIPELINE_OK = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "run = Path(sys.argv[sys.argv.index('--output') + 1])\n"
    "(run / 'pipeline_started.txt').write_text('yes', encoding='utf-8')\n"
    "(run / 'run_status.json').write_text(json.dumps({'state': 'completed_for_review',"
    " 'finished_utc': 'stub'}), encoding='utf-8')\n"
    "sys.exit(0)\n")
PIPELINE_SIGNAL = (
    "import json, signal, sys, time\n"
    "from pathlib import Path\n"
    "run = Path(sys.argv[sys.argv.index('--output') + 1])\n"
    "(run / 'pipeline_started.txt').write_text('yes', encoding='utf-8')\n"
    "(run / 'run_status.json').write_text(json.dumps({'state': 'started',"
    " 'stage': 'training'}), encoding='utf-8')\n"
    "state = {'sig': None}\n"
    "def handler(signum, frame):\n"
    "    state['sig'] = signum\n"
    "    (run / 'stub_signal.txt').write_text(str(signum), encoding='utf-8')\n"
    "for name in ('SIGUSR1', 'SIGTERM', 'SIGINT'):\n"
    "    sig = getattr(signal, name, None)\n"
    "    if sig is not None:\n"
    "        signal.signal(sig, handler)\n"
    "deadline = time.time() + 20\n"
    "while state['sig'] is None and time.time() < deadline:\n"
    "    time.sleep(0.05)\n"
    "sys.exit(143 if state['sig'] else 2)\n")


class SlurmLifecycleCase(unittest.TestCase):
    def setUp(self):
        shell = shell_helpers.find_shell()
        if shell is None:
            self.skipTest("nessuna shell bash/sh disponibile: test di ciclo di vita Slurm "
                          "saltato in modo esplicito")
        self.shell = shell
        self.env = dict(os.environ)
        self.env.update({"SLURM_JOB_ID": "999999", "POSTERIOR_PYTHON": sys.executable,
                         "PYTHONDONTWRITEBYTECODE": "1"})
        # PATH controllato dentro la shell: serve mkdir, non l'ambiente esterno.
        self.env["PATH"] = "/usr/bin:/bin"
        self.tmp_root = self._shell_tmp()
        self.root = Path(self.tmp_root) / ("posterior_slurm_" + str(os.getpid()) + "_" +
                                          self._testMethodName[:24])
        if self.root.exists():
            shutil.rmtree(self.root)
        (self.root / "run" / "code").mkdir(parents=True)
        (self.root / "project" / "env_automind" / "bin").mkdir(parents=True)
        (self.root / "project" / "env_automind" / "bin" / "activate").write_text(
            "", encoding="utf-8")
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)

    def _shell_tmp(self):
        if os.name != "nt":
            # Sul nodo Linux /tmp e' gia' un percorso della shell.
            return Path(tempfile.gettempdir())
        completed = subprocess.run([self.shell, "-c", "cd /tmp && pwd -W"],
                                   capture_output=True, text=True, env=self.env)
        if completed.returncode != 0 or not completed.stdout.strip():
            self.skipTest("impossibile determinare la mappatura di /tmp: " +
                          completed.stderr.strip())
        return Path(completed.stdout.strip())

    def to_msys(self, path):
        """Percorso per la shell: `/tmp/...` sotto la radice temporanea MSYS,
        altrimenti `/c/...`."""
        resolved = Path(path).resolve()
        if os.name != "nt":
            return resolved.as_posix()
        try:
            relative = resolved.relative_to(Path(self.tmp_root).resolve())
        except ValueError:
            drive, rest = os.path.splitdrive(str(resolved))
            return "/" + drive[0].lower() + rest.replace("\\", "/")
        return "/tmp/" + relative.as_posix()

    def write_stubs(self, verify=VERIFY_OK, tests=TEST_OK, pipeline=PIPELINE_OK):
        code = self.root / "run" / "code"
        for name in FINALIZER_FILES:
            shutil.copyfile(PACKAGE / name, code / name)
        (code / "verifica_pacchetto.py").write_text(verify, encoding="utf-8")
        (code / "test_stub.py").write_text(tests, encoding="utf-8")
        (code / "run_pipeline.py").write_text(pipeline, encoding="utf-8")

    def run_slurm(self):
        run = self.root / "run"
        project = self.root / "project"
        command = [self.shell, self.to_msys(SLURM), self.to_msys(run),
                   "/base", self.to_msys(project),
                   "/prior", "0" * 64]
        completed = subprocess.run(command, capture_output=True, text=True, env=self.env,
                                   cwd=str(self.root))
        return completed, run

    def read_status(self, run):
        path = run / "run_status.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def read_exit(self, run):
        path = run / "job_exit.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


class TestPrerequisitesFailFast(SlurmLifecycleCase):
    def test_integrity_failure_blocks_pipeline_and_stays_nonzero(self):
        self.write_stubs(verify=VERIFY_FAIL)
        completed, run = self.run_slurm()
        self.assertNotEqual(completed.returncode, 0)
        self.assertFalse((run / "pipeline_started.txt").exists(),
                         "il pipeline non deve partire con il pacchetto non integro")
        self.assertEqual(self.read_status(run).get("state"), "failed_prerequisites")
        exit_state = self.read_exit(run)
        self.assertEqual(exit_state.get("exit_code"), completed.returncode)
        self.assertTrue(exit_state.get("incomplete"))
        self.assertTrue((run / "RAPPORTO.md").is_file())

    def test_failing_local_tests_block_pipeline(self):
        self.write_stubs(tests=TEST_FAIL)
        completed, run = self.run_slurm()
        self.assertNotEqual(completed.returncode, 0)
        self.assertFalse((run / "pipeline_started.txt").exists(),
                         "il pipeline non deve partire con i test locali falliti")
        self.assertEqual(self.read_status(run).get("state"), "failed_prerequisites")
        self.assertTrue(self.read_exit(run).get("incomplete"))


class TestHappyPath(SlurmLifecycleCase):
    def test_completed_run_exits_zero_and_records_real_child_code(self):
        self.write_stubs()
        completed, run = self.run_slurm()
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        self.assertTrue((run / "pipeline_started.txt").is_file())
        self.assertEqual((run / "pipeline_rc.txt").read_text(encoding="utf-8").strip(), "0")
        exit_state = self.read_exit(run)
        self.assertEqual(exit_state.get("exit_code"), 0)
        self.assertFalse(exit_state.get("incomplete"))
        self.assertEqual(self.read_status(run).get("state"), "completed_for_review")


class TestSignalsNeverClaimZero(SlurmLifecycleCase):
    def test_usr1_then_term_leaves_nonzero_incomplete_state(self):
        self.write_stubs(pipeline=PIPELINE_SIGNAL)
        run = self.root / "run"
        project = self.root / "project"
        driver = self.root / "driver.sh"
        driver.write_text(
            "PATH=/usr/bin:/bin; export PATH\n"
            "python_bin=\"$1\"; shell=\"$2\"; script=\"$3\"; run=\"$4\"; base=\"$5\"; project=\"$6\"\n"
            "prior=\"$7\"; sha=\"$8\"\n"
            "\"$shell\" \"$script\" \"$run\" \"$base\" \"$project\" \"$prior\" \"$sha\" &\n"
            "job=$!\n"
            "ready=0; i=0\n"
            "while [ \"$i\" -lt 300 ]; do\n"
            "    if [ -f \"$run/pipeline_started.txt\" ]; then ready=1; break; fi\n"
            "    if ! kill -0 \"$job\" 2>/dev/null; then break; fi\n"
            "    sleep 0.1\n"
            "    i=$((i + 1))\n"
            "done\n"
            "if [ \"$ready\" -ne 1 ]; then kill -TERM \"$job\" 2>/dev/null; wait \"$job\"; exit 2; fi\n"
            "kill -USR1 \"$job\" 2>/dev/null\n"
            "\"$python_bin\" -c 'import time,sys; time.sleep(float(sys.argv[1]))' 2.0\n"
            "kill -TERM \"$job\" 2>/dev/null\n"
            "wait \"$job\"\n"
            "rc=$?\n"
            "echo \"DRIVER_RC=$rc\"\n"
            "exit \"$rc\"\n", encoding="utf-8", newline="\n")
        completed = subprocess.run(
            [self.shell, self.to_msys(driver), sys.executable, self.to_msys(self.shell),
             self.to_msys(SLURM),
             self.to_msys(run), "/base", self.to_msys(project), "/prior", "0" * 64],
            capture_output=True, text=True, env=self.env, cwd=str(self.root))
        self.assertNotEqual(completed.returncode, 0,
                            "uno stop da segnale non puo uscire con 0")
        self.assertTrue((run / "signal" / "signal_USR1.json").is_file(),
                        "il segnale di anticipo deve restare registrato")
        exit_state = self.read_exit(run)
        self.assertNotEqual(exit_state.get("exit_code"), 0)
        self.assertTrue(exit_state.get("incomplete"))
        self.assertNotEqual(self.read_status(run).get("state"), "completed_for_review")
        self.assertTrue((run / "RAPPORTO.md").is_file())


if __name__ == "__main__":
    unittest.main()
