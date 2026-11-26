"""Frozen MK1 statistics on fixed baseline-owned anchors, not re-detection."""
from copy import deepcopy
import numpy as np
import feature_contract as fc
import contratto5 as c5
import mk1_backend as mk
import procedura
import misure_dopo20 as md
import filtro_v43 as fv


def add_height(record, trace):
    record = deepcopy(record)
    heights = np.asarray(trace['burst_heights'], float)
    features = dict(record.get('features') or {})
    features[c5.HEIGHT] = float(heights.mean()) if len(heights) else None
    record.update(features=features, feature_order=c5.FEATURES_5, detected=len(heights),
                  height_definition='mean(rate at all anchored peaks), not mean kernel or maximum of whole trace')
    values = np.asarray([features.get(n, np.nan) for n in c5.FEATURES_5], float)
    record['valid5'] = bool(record['state'] == 'measured' and len(heights) >= 3
                            and fc.valid_mask(values[None, :], c5.FEATURES_5)[0])
    if not len(heights): record['state'] = 'no_bursts_legitimate'
    return record


class CachedBackend(mk.Backend):
    """Only reuses exactly computed rate/detection; author formulas stay frozen."""
    def __init__(self, options, trace, detection):
        super().__init__(options)
        self.fixed_trace, self.fixed_detection = trace, detection

    def rate(self, trains, spike_fs, duration):
        return self.fixed_trace

    def events(self, trains, duration):
        return self.fixed_detection


def make_filter_record(base, backend, indices, duration, trace, filter_result):
    t, rate = trace['t'], trace['rate']
    fs = 1./float(t[1]-t[0])
    noise = mk.analysis_noise(len(rate))
    burst = mk.burst_from_indices(rate, fs, indices, backend.kwargs, backend.ss, noise)
    features, outcome = mk.extract_features(burst, backend.ss)
    record = deepcopy(base)
    record.update(features=features, state=outcome['state'], outcome=outcome,
                  legitimate_outcome=outcome['state'] in mk.LEGITIMATE_OUTCOMES)
    record['burst'] = dict(anchored=len(indices), times_s=[x/fs for x in indices],
                           heights=[float(x) for x in burst['burst_heights']],
                           frequency_hz=len(indices)/duration, frequency_per_min=60*len(indices)/duration,
                           frequency_definition='all retained baseline anchors / observed duration')
    record['detection'] = dict(native_total=len(filter_result['events']), **filter_result['veto'])
    record['provenance']['detection'] = dict(detector='v43_filtro',
                                            rule='exact native intersection, inherited v42 anchor ownership',
                                            calibration='v42 and v43 independently calibrated; no third calibration')
    out_trace = dict(t=t, rate=rate, burst_times=np.asarray(indices, float)/fs,
                     burst_heights=np.asarray(burst['burst_heights'], float))
    return add_height(record, out_trace), out_trace


def measure(trains, fs_spikes, duration, options, detections, targets):
    backend = mk.Backend(options)
    shared = backend.rate(trains, fs_spikes, duration)
    records, traces = {}, {}
    for v in ('v42', 'v43'):
        rec, tr = CachedBackend(options, shared, detections[v]).extract(trains, fs_spikes, duration)
        if v == 'v43':
            rec['detection']['v43_total'] = rec['detection'].pop('v42_total')
            rec['provenance']['detection']['detector'] = 'v43 frozen, original recalibration'
        records[v], traces[v] = add_height(rec, tr), tr
    t, rate = shared
    fs_rate = 1./float(t[1]-t[0])
    anchors = np.rint(traces['v42']['burst_times']*fs_rate).astype(int)
    owners, rejected = fv.baseline_owners(detections['v42']['events'], anchors, rate, fs_rate,
                                          backend.kwargs['burst_wlen'], mk.analysis_noise(len(rate)),
                                          procedura.anchor_indices_v2)
    indices = fv.filtered_anchor_indices(detections['v42']['events'], detections['v43_filtro']['events'], owners)
    records['v43_filtro'], traces['v43_filtro'] = make_filter_record(
        records['v42'], backend, indices, duration, traces['v42'], detections['v43_filtro'])
    filter_record = records['v43_filtro']
    filter_record['baseline_anchor_rejections'] = deepcopy(records['v42']['anchor_rejections'])
    owned_events = set(owners.values())
    original_indices = {fv.event_key(e): i for i, e in enumerate(detections['v42']['events'])}
    filter_record['anchor_rejections'] = [dict(index=j, source_v42_index=original_indices[fv.event_key(e)],
                                               reason='no_owned_anchor_in_complete_v42')
                                           for j, e in enumerate(detections['v43_filtro']['events'])
                                           if original_indices[fv.event_key(e)] not in owned_events]
    filter_record['anchor_rejected_count'] = len(filter_record['anchor_rejections'])
    if len(indices) + filter_record['anchor_rejected_count'] != len(detections['v43_filtro']['events']):
        raise ValueError('Censimento ancore filtro non coerente')
    if not set(indices).issubset(set(anchors)):
        raise ValueError('Nuove ancore nel filtro')
    for v in fv.VERSIONS:
        if not np.array_equal(traces[v]['rate'], rate) or not np.array_equal(traces[v]['t'], t):
            raise ValueError('Rate modificato fra bracci')
    summaries = {}
    for v, rec in records.items():
        features = rec.get('features') or {}
        late = md.late_stats(rec['burst']['times_s'])
        per = md.per_burst_values(traces[v], backend, features, mk)
        summaries[v] = dict(late=late, per_burst=per,
                             D_late={tid: md.d_late(late['ibi_late'], late['cv_late'],
                                                    features.get('burst_width_mean'),
                                                    features.get('burst_offset_time_mean'), target)
                                     for tid, target in targets.items()})
    mapping = dict(owners=[dict(anchor_index=k, native_event_index=i) for k, i in owners.items()],
                   baseline_rejections=rejected, kept_anchor_indices=indices,
                   native_subset_verified=True, anchor_subset_verified=True)
    return records, traces, summaries, mapping


def measure_context(trains, fs_spikes, duration, options, detection, targets, shared):
    backend=CachedBackend(options, shared, detection)
    rec,tr=backend.extract(trains,fs_spikes,duration)
    rec['detection']['context_total']=rec['detection'].pop('v42_total')
    rec['provenance']['detection']=dict(detector='contesto_v1_exploratory',
        score='excess / max(local variability, matched global variability, independent floor)',
        calibration='fixed pooled-null cutoff; no per-record refit',
        geometry='frozen native proposals; decision cores do not redefine widths')
    rec=add_height(rec,tr)
    features=rec.get('features') or {}
    late=md.late_stats(rec['burst']['times_s'])
    summary=dict(late=late,per_burst=md.per_burst_values(tr,backend,features,mk),
        D_late={tid:md.d_late(late['ibi_late'],late['cv_late'],features.get('burst_width_mean'),
                             features.get('burst_offset_time_mean'),target) for tid,target in targets.items()})
    return rec,tr,summary


def compare_reference(record, reference, tolerance, check_thresholds=True):
    problems = []
    if record['state'] != reference['state']:
        problems.append('stato diverso')
    a, b = record['burst'], reference['burst']
    for name in ('times_s', 'heights'):
        x, y = a[name], b[name]
        atol = tolerance['burst_times_atol_s'] if name == 'times_s' else tolerance['atol']
        if len(x) != len(y) or not np.allclose(x, y, rtol=0 if name == 'times_s' else tolerance['rtol'], atol=atol):
            problems.append(name+' diverso')
    if a['anchored'] != b['anchored']:
        problems.append('numero ancore diverso')
    for name in set(record.get('features') or {}) | set(reference.get('features') or {}):
        x, y = (record.get('features') or {}).get(name), (reference.get('features') or {}).get(name)
        if x is None or y is None:
            equal = x is None and y is None
        else:
            equal = np.isclose(x, y, rtol=tolerance['rtol'], atol=tolerance['atol'])
        if not equal: problems.append('feature diversa: '+name)
    for name in ('P_threshold_short', 'P_threshold_long') if check_thresholds else ():
        x, y = record['detection'][name], reference['detection'][name]
        if not np.isclose(x, y, rtol=tolerance['rtol'], atol=tolerance['atol']):
            problems.append('soglia diversa: '+name)
    return dict(ok=not problems, problems=problems)
