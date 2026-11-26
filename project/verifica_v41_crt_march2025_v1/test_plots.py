"""Resa reale del pannello cieco. Saltato senza Matplotlib (locale); sull'HPC non fatale."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import plots
import run

try:
    import matplotlib  # noqa: F401
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


@unittest.skipUnless(HAVE_MPL, 'Matplotlib assente: resa verificata solo sull HPC')
class PlotTests(unittest.TestCase):
    def test_blind_panel(self):
        rng = np.random.default_rng(0)
        trains = [np.sort(rng.uniform(0, 60, 200)) for _ in range(12)]
        t, rate = run.population_rate(trains, 20., 40., 12)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            plots.blind_panel(Path(td) / 'p', t, rate, trains, 20., 40., 'X00')
            self.assertGreater((Path(td) / 'p.png').stat().st_size, 5000)
            self.assertGreater((Path(td) / 'p.svg').stat().st_size, 5000)


if __name__ == '__main__':
    unittest.main()
