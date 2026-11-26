"""Direct calls to installed Demo2 analysis; no custom detector or anchors."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import feature_contract as fc
import json_safe
import spiq_io

MEASUREMENT_SEED = 20261013


def real_spikes(channels, fs_hz, duration_s):
    from automind.utils import data_utils
    arrays = spiq_io.to_samples(channels, fs_hz)
    spikes = data_utils.convert_spike_array_to_dict(arrays, fs_hz, 'exc_spikes')
    if len(spikes.get('exc_spikes', {})) != len(channels):
        raise ValueError('Original converter did not retain every recorded channel')
    spikes['t_end'] = float(duration_s)
    return spikes


def measure(spikes, original_params, folder, trace_name='rate_trace.npz'):
    from automind.utils import analysis_utils
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Authors pop t_end and may mutate the arguments: preserve independent inputs.
    np.random.seed(MEASUREMENT_SEED)
    frame, rates, burst = analysis_utils.compute_spike_burst_features(
        deepcopy(spikes), deepcopy(original_params))
    t = np.asarray(rates['t_ds'], dtype=float)
    rate = np.asarray(rates['avgpop_rate'], dtype=float)
    anchors = np.asarray(burst['burst_times'], dtype=float)
    heights = np.asarray(burst['burst_heights'], dtype=float)
    if (t.ndim != 1 or t.shape != rate.shape or not len(t) or
            not np.isfinite(t).all() or not np.isfinite(rate).all() or
            not np.all(np.diff(t) > 0) or anchors.shape != heights.shape or
            not np.isfinite(anchors).all() or not np.isfinite(heights).all()):
        raise ValueError('Invalid arrays returned by original analysis')
    np.savez_compressed(folder / trace_name, t=t, rate=rate,
                        burst_times=anchors, burst_heights=heights)
    frame.to_csv(folder / 'author_all_features.csv', index=False)
    features = {name: (float(frame.iloc[0][name]) if len(frame) and name in frame else None)
                for name in fc.FEATURES_4}
    kernels = len(burst.get('burst_kernels', []))
    if kernels <= 1:
        state = 'insufficient_bursts'
    elif any(v is None or not np.isfinite(v) for v in features.values()):
        state = 'insufficient_statistic'
    elif any(v <= 0 for v in features.values()):
        state = 'excluded_feature_domain'
    else:
        state = 'measured'
    record = {'state': state, 'features': features, 'feature_order': fc.FEATURES_4,
              'detected': len(anchors), 'kernels_used_by_author': kernels,
              'frequency_per_min': len(anchors) * 60 / float(spikes['t_end']),
              'duration_s': float(spikes['t_end']), 'negative_rate_samples': int((rate < 0).sum()),
              'measurement_seed': MEASUREMENT_SEED,
              'analysis': 'automind.utils.analysis_utils.compute_spike_burst_features',
              'original_configuration_unchanged': True, 'custom_detector_used': False,
              'conditionable_before_saved_transform_check': state == 'measured'}
    json_safe.write_json(folder / 'analysis.json', record)
    return record, {'t': t, 'rate': rate, 'burst_times': anchors, 'burst_heights': heights}
