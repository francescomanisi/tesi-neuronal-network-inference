"""Three extractors on the same native observation; frozen MK1 measurement."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import compare_extract as frozen
import contratto5 as c5
import detector_v43
import json_safe
import mk1_backend


class V43Backend(mk1_backend.Backend):
    def __init__(self, options):
        super().__init__(options)
        self.provenance = deepcopy(self.provenance)
        self.provenance['detection'].update(
            detector='v4.3 complete, frozen job147844; not filter-only',
            noise_floor='max(MAD floor, sqrt(slow occupancy background))',
            calibration='frozen v4.3 surrogates, both scales')

    def events(self, trains, duration):
        return detector_v43.detect(trains, duration)


def measure_all(trains, fs, duration, params, folder, options):
    folder = Path(folder)
    records = frozen.measure_both(trains, fs, duration, params, folder, options)
    record, trace = V43Backend(options).extract(trains, fs, duration)
    record['detection']['v43_total'] = record['detection'].pop('v42_total')
    records['v43'] = frozen.add_height(record, trace)
    with np.load(folder / 'v42/rate_trace.npz', allow_pickle=False) as z:
        if (not np.array_equal(z['t'], trace['t']) or
                not np.array_equal(z['rate'], trace['rate'])):
            raise ValueError('v4.2 and v4.3 do not observe exactly the same signed rate')
    dest = folder / 'v43'
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / 'rate_trace.npz', **trace)
    pd.DataFrame([records['v43']['features']], columns=c5.FEATURES_5).to_csv(
        dest / 'features5.csv', index=False)
    json_safe.write_json(dest / 'measurement.json', records['v43'])
    context = {'observation': 'all native recorded exc units, including silent units; no proxy MEA60',
               'unit_count': len(trains), 'spike_fs_hz': fs, 'duration_s': duration,
               'methods': list(c5.MEASUREMENT_METHODS), 'same_rate_verified': True,
               'v42_detection_and_measurement': 'unchanged copied backend',
               'v43_detection': 'full frozen version, independent surrogate recalibration',
               'statistics': 'same MK1 formulas and anchor_indices_v2 for both detectors'}
    json_safe.write_json(folder / 'measurement_context.json', context)
    return records
