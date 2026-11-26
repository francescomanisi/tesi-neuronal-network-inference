"""Esporta, per le simulazioni del training gia' analizzate dal job 146873, i conteggi per canale a 100 ms nella
stessa vista MEA a 60 canali (stesso ordine e stessi semi di run.py), gli eventi v4.2 e il rate E nativo a 10 ms.
Servono a disegnare in locale raster e rate nello stile della Demo 2. Nessuna simulazione nuova, nessun training.
I risultati sono confrontati con risultati.json del job 146873 (reclutamento e contrasto devono coincidere).
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as base_run  # noqa: E402  (parse_raw, collect, TRAINING_GLOB, MEA_SEED dal job 146873)


def worker(raw, out, seed):
    import detector_v2
    import detector_v42
    import features
    import procedura as pr
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    spikes, excluded = base_run.parse_raw(raw)
    if excluded:
        (out / 'result.json').write_text(json.dumps(dict(state='escluso_' + excluded)))
        return
    mea, info = pr.mea_view(spikes, seed)
    trains = list(mea['exc_spikes'].values())
    duration = float(mea['t_end'])
    counts = detector_v2.bin_counts(trains, duration, detector_v42.CONFIG['short']['bin_s'])
    det = detector_v42.detect_counts(counts, duration)
    res = features.summarize(counts, det['events'], det['summary']['active_channels'])
    # rate nativo della popolazione E (spike/s per neurone) a 10 ms, solo per visualizzazione
    exc = [v for v in spikes.get('exc_spikes', {}).values()]
    edges = np.arange(0, duration + 1e-9, 0.01)
    allsp = np.concatenate(exc) if exc else np.array([])
    rate_e = np.histogram(allsp, edges)[0] / max(1, len(exc)) / 0.01
    np.savez_compressed(out / 'galleria.npz', counts=np.minimum(counts, 255).astype(np.uint8),
                        rate_e_10ms=rate_e.astype(np.float32), n_exc=len(exc))
    ev = [dict(start_s=e['start_s'], end_s=e['end_s'], peak_s=e['peak_s'], scale=e.get('scale')) for e in det['events']]
    (out / 'result.json').write_text(json.dumps(dict(state='esportata', eventi=ev, mea_info=info,
                                                     active=det['summary']['active_channels'],
                                                     riassunto=res[0] if res else None), default=float))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true'); p.add_argument('--raw'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True); p.add_argument('--base', default='/scratch1/fmanisi/automind_sara_test')
    a = p.parse_args()
    if a.worker:
        worker(a.raw, a.out, a.seed); return 0
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    try:
        training, _, _ = base_run.collect(Path(a.base))
        if not training:
            raise RuntimeError('Nessuna simulazione del training trovata')
        items = [('T%03d' % i, pth, base_run.MEA_SEED + i) for i, pth in enumerate(training)]
        (out / 'selezione.json').write_text(json.dumps([[t, str(pth), s] for t, pth, s in items], indent=1))
        workers = max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
        fails = []

        def one(it):
            task, raw, seed = it
            dest = out / 'galleria' / task; dest.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', '--raw', str(raw), '--out', str(dest),
                   '--seed', str(seed)]
            with (dest / 'worker.log').open('w') as log:
                try:
                    rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800).returncode
                except subprocess.TimeoutExpired:
                    rc = 'timeout'
            if rc:
                fails.append(dict(task=task, rc=rc))
        t0 = time.time()
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, items))
        (out / 'fallimenti.json').write_text(json.dumps(fails, indent=1))
        (out / 'run_status.json').write_text(json.dumps(dict(state='complete', n=len(items), fallimenti=len(fails),
                                                             secondi=time.time() - t0)))
        return 0
    except Exception:
        (out / 'run_status.json').write_text(json.dumps(dict(state='failed', error=traceback.format_exc())))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
