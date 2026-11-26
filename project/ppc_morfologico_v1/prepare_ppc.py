"""Read-only provenance and prerequisites for existing posterior models."""
import argparse
import hashlib
import json
from pathlib import Path

NAMES = ('posterior_temporal_4feat', 'posterior_temporale_morfologico_6feat')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def inspect(run, params):
    import matplotlib  # Fail before submission if plotting dependency is absent.
    status = json.loads((run / 'run_status.json').read_text())
    exit_state = json.loads((run / 'job_exit.json').read_text())
    if status.get('state') != 'completed_for_review' or status.get('exit_code') != 0:
        raise ValueError('Training run incomplete or failed')
    if exit_state.get('exit_code') != 0 or exit_state.get('incomplete') is not False:
        raise ValueError('Training job exit is not successful')
    from simulate_ppc import preflight
    paths = [params, run / 'run_status.json', run / 'job_exit.json']
    paths += list((run / 'target').glob('*'))
    for name in NAMES:
        model = run / 'models' / name
        samples = run / 'samples' / name / (name + '_samples_physical.csv')
        preflight(samples, model, run / 'target', params, require_slurm=False)
        import pandas as pd
        import numpy as np
        import feature_contract as fc
        a = pd.read_csv(samples)[fc.THETA_NAMES].iloc[:20].to_numpy(float)
        if a.shape != (20, 28) or not np.isfinite(a).all():
            raise ValueError('Need twenty finite 28D circuits per model')
        paths += [samples, model / 'posterior.pickle', model / 'density_estimator.pickle']
    return {str(p.resolve()): digest(p) for p in paths if p.is_file()}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('params', type=Path)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--out', type=Path)
    p.add_argument('--verify', type=Path)
    a = p.parse_args()
    hashes = inspect(a.run, a.params)
    if a.verify and hashes != json.loads(a.verify.read_text())['sha256']:
        raise ValueError('Protected inputs changed')
    if a.out:
        (a.out / 'inputs.json').write_text(json.dumps({'training_run': str(a.run), 'sha256': hashes}, indent=2) + '\n')
    print('PPC prerequisites and input hashes verified; no training or simulation performed.')

if __name__ == '__main__':
    main()
