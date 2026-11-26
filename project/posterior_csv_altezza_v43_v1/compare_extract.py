"""Due estrattori congelati sulla medesima osservazione nativa; mai proxy MEA60."""
from pathlib import Path
import numpy as np
import pandas as pd
import author_measure
import contratto5 as c5
import feature_contract as fc
import json_safe


def add_height(record, trace):
    record = dict(record)
    heights = np.asarray(trace['burst_heights'], dtype=float)
    features = dict(record.get('features') or {})
    features[c5.HEIGHT] = float(heights.mean()) if len(heights) else None
    record.update(features=features, feature_order=c5.FEATURES_5,
                  detected=int(len(trace['burst_times'])),
                  height_definition='mean(rate at all anchored peaks), not mean kernel or maximum of whole trace')
    values = np.asarray([features.get(n, np.nan) for n in c5.FEATURES_5], dtype=float)
    valid = (record['state'] == 'measured' and record['detected'] >= 3
             and fc.valid_mask(values[None, :], c5.FEATURES_5)[0])
    record['valid5'] = bool(valid)
    if record['detected'] == 0:
        record['state'] = 'no_bursts_legitimate'
    return record


def measure_both(trains, fs, duration, params, folder, options):
    from mk1_backend_v43 import Backend
    folder = Path(folder)
    out, traces = {}, {}
    # Identico formato in campioni per entrambi: medesimo preprocessing Demo2.
    # I dati nativi non vengono raggruppati; tutte le unita exc, anche silenti.
    spikes = author_measure.real_spikes(trains, fs, duration)
    rec, trace = author_measure.measure(spikes, params, folder / 'originale')
    out['originale'], traces['originale'] = add_height(rec, trace), trace
    rec, trace = Backend(options).extract(trains, fs, duration)
    out['v43'], traces['v43'] = add_height(rec, trace), trace
    a, b = traces['originale'], traces['v43']
    if (a['t'].shape != b['t'].shape or not np.array_equal(a['t'], b['t']) or
            not np.allclose(a['rate'], b['rate'], rtol=1e-8, atol=1e-10)):
        raise ValueError('I due estrattori non osservano lo stesso rate: confronto interrotto')
    for method in out:
        dest = folder / method
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest / 'rate_trace.npz', **traces[method])
        # File comune di scambio: solo cinque misure; non finge un CSV ufficiale.
        pd.DataFrame([out[method]['features']], columns=c5.FEATURES_5).to_csv(
            dest / 'features5.csv', index=False)
        json_safe.write_json(dest / 'measurement.json', out[method])
    json_safe.write_json(folder / 'measurement_context.json', {
        'observation': 'all native exc recorded units; no MEA grouping',
        'unit_count': len(trains), 'spike_fs_hz': fs, 'duration_s': duration,
        'common_rounding': 'round(t*fs)/fs for rate in both paths; v43 events use original times',
        'same_rate_verified': True})
    return out
