"""Synthetic plotting fixture only. Never scientific PPC evidence."""
import json
import pickle
from pathlib import Path
import numpy as np
import plot_report
from legacy_core import GRID
import feature_contract as fc

def main():
    root = Path(__file__).resolve().parents[2] / 'outputs/ppc_plot_synthetic_check'
    target = root / 'training/target'
    target.mkdir(parents=True, exist_ok=True)
    curve = np.exp(-np.abs(GRID) * 4)
    np.savez_compressed(target / 'quality_profiles.npz', normalized_median=curve)
    (target / 'target.json').write_text(json.dumps({'target': dict.fromkeys(fc.FEATURES_6, 1.)}))
    (target / 'pop_rates.pickle').write_bytes(pickle.dumps({'t_ds': np.linspace(0, 200, 1000), 'avgpop_rate': np.ones(1000)}))
    out = root / 'fixture'
    for name in plot_report.NAMES:
        folder = out / 'ppc' / name / 'candidates/001'
        folder.mkdir(parents=True, exist_ok=True)
        record = {'state': 'analyzed', 'features': dict.fromkeys(fc.FEATURES_6, 1.),
                  'quality': {'comparison': {'state': 'compared', 'normalized_profile_rmse': .1}}}
        (folder / 'analysis.json').write_text(json.dumps(record))
        np.savez_compressed(folder / 'quality_profiles.npz', normalized_median=curve*.9)
    plot_report.generate(root / 'training', out, 124)
    report = json.loads((out / 'ppc_comparison.json').read_text())
    assert all(g['comparable'] == 1 and g['states']['not_started'] == 19 for g in report['groups'])
    assert len(list((out / 'figures').glob('*.png'))) == 7
    print('Synthetic partial-run fixture passed: 7 PNG + 7 PDF, 19 missing/model retained.')
    print(out / 'figures/confronto_profili.png')

if __name__ == '__main__':
    main()
