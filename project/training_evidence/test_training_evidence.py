"""Focused tests for summarize_training_evidence using small synthetic tar fixtures."""
import csv
import hashlib
import io
import json
import math
import os
import tarfile
import tempfile
import unittest

import summarize_training_evidence as s

LOG = ('interval', 'width', 'offset')
COL = s.COLUMN


def targets(**over):
    base = {'burst_interval_mean': 1.0, 'burst_width_mean': 1.0,
            'burst_offset_time_mean': 1.0, 'burst_interval_cv': 0.0,
            'burst_mean_fr_mean': 1.0, 'burst_numsubpeaks_mean': 2.0}
    base.update(over)
    return base


def feature_error(short, value, target, limits=None):
    limits = limits or {'timing_ratio': 1.25, 'cv_abs': 0.1,
                        'mean_fr_ratio_abs': 0.1, 'subpeaks_abs': 1.0}
    if short in LOG:
        return abs(math.log(value / target)) / math.log(limits['timing_ratio'])
    if short == 'cv':
        return abs(value - target) / limits['cv_abs']
    if short == 'burst_mean_fr_mean':
        return abs(value - target) / limits['mean_fr_ratio_abs']
    return abs(value - target) / limits['subpeaks_abs']


def sha(path):
    with open(path, 'rb') as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def candidate(row_id, values, selected_by, batch=1, random=2, tgt=None):
    tgt = tgt or targets()
    full = dict(targets())
    full.update({COL[k]: v for k, v in values.items()})
    errors = {}
    for key in s.FEATURES:
        try:
            errors[key] = feature_error(key, full[COL[key]], tgt[COL[key]])
        except (TypeError, ValueError, ZeroDivisionError):
            errors[key] = 0.0
    row = {'_data_row': row_id, 'selected_by': list(selected_by),
           'params_settings.batch_seed': batch, 'params_settings.random_seed': random,
           'worst_timing_error': max(errors[k] for k in s.TIMING),
           'worst_joint_error': max(errors.values())}
    row.update(full)
    return row


def default_members(tgt=None, cands=None, protocol=None, joint=None, status=None,
                    comparison=None):
    return {
        s.REQUIRED[0]: {'target': tgt or targets(),
                        'training_configuration_provenance_verified': False},
        s.REQUIRED[1]: cands if cands is not None else [candidate(1, {}, ['joint', 'timing'])],
        s.REQUIRED[2]: joint or {
            'counts': {'rows': 1000, 'temporal_eligible': 800,
                       'morph_invalid_or_missing': 50, 'joint_eligible': 700},
            'gates': {'strict': {'timing': 1, 'morphology': 2, 'joint': 0},
                      'primary': {'timing': 5, 'morphology': 6, 'joint': 3},
                      'lenient': {'timing': 20, 'morphology': 25, 'joint': 15}}},
        s.REQUIRED[3]: protocol or {
            'limits': {'timing_ratio': 1.25, 'cv_abs': 0.1,
                       'mean_fr_ratio_abs': 0.1, 'subpeaks_abs': 1.0},
            'factors': {'strict': 0.75, 'primary': 1.0, 'lenient': 1.5}},
        s.REQUIRED[4]: status or {'state': 'completed_for_review'},
        s.REQUIRED[5]: comparison if comparison is not None else {},
    }


def make_archive(path, members, duplicates=(), nonregular=()):
    with tarfile.open(path, 'w:gz') as tf:
        for name, payload in members.items():
            if name in nonregular:
                info = tarfile.TarInfo(name)
                info.type = tarfile.SYMTYPE
                info.linkname = 'missing-destination'
                tf.addfile(info)
                continue
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode('utf-8')
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        for name in duplicates:
            data = json.dumps(members[name]).encode('utf-8')
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.archive = os.path.join(self.root, 'report.tar.gz')
        self.out = os.path.join(self.root, 'out')

    def tearDown(self):
        self._tmp.cleanup()

    def build(self, members=None, **kwargs):
        members = members if members is not None else default_members()
        make_archive(self.archive, members, kwargs.get('duplicates', ()),
                     kwargs.get('nonregular', ()))
        return members

    def run_report(self, out=None):
        return s.generate_report(self.archive, out or self.out)

    # -- formula / rank recovery -------------------------------------------------
    def test_formula_rank_and_failed_features(self):
        cands = [
            candidate(1, {}, ['joint', 'timing']),
            candidate(5, {}, ['joint', 'timing']),
            candidate(2, {'cv': 0.05, 'burst_mean_fr_mean': 1.05}, ['timing']),
            candidate(3, {'interval': 1.5}, ['joint']),
        ]
        self.build(default_members(cands=cands))
        ev = self.run_report()

        self.assertEqual(ev['report_archive_sha256'], sha(self.archive))
        self.assertTrue(ev['report_archive_unchanged'])
        worst = {row['row_id']: row for row in
                 ev['shortlist_calculations_this_script']['best_joint_saved']}
        self.assertEqual([r['row_id'] for r in ev['shortlist_calculations_this_script']['best_joint_saved']],
                         [1, 5, 3])
        self.assertEqual(worst[3]['failed_primary'], ['interval'])
        self.assertEqual(worst[3]['failed_lenient'], ['interval'])
        self.assertEqual(worst[1]['failed_primary'], [])
        timing_order = [r['row_id'] for r in
                        ev['shortlist_calculations_this_script']['best_timing_saved']]
        self.assertEqual(timing_order, [1, 5, 2])

        with open(os.path.join(self.out, 'candidate_gaps.csv'), encoding='utf-8') as handle:
            lines = handle.read().strip().splitlines()
        self.assertEqual(len(lines) - 1, 6 * len(cands))
        header = lines[0].split(',')
        self.assertEqual(header[8], 'normalized_error')
        expected = feature_error('interval', 1.5, 1.0)
        observed = [float(row.split(',')[8]) for row in lines[2:]]
        self.assertTrue(any(math.isclose(value, expected, rel_tol=1e-9) for value in observed))
        self.assertTrue(os.path.isfile(os.path.join(self.out, 'RIEPILOGO.md')))

    # -- malformed / missing / duplicate / nonregular ----------------------------
    def test_missing_member_rejected(self):
        members = default_members()
        del members[s.REQUIRED[0]]
        self.build(members)
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_invalid_json_rejected(self):
        members = default_members()
        members[s.REQUIRED[1]] = b'{not valid json'
        self.build(members)
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_duplicate_member_rejected(self):
        self.build(duplicates=(s.REQUIRED[4],))
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_nonregular_member_rejected(self):
        self.build(nonregular=(s.REQUIRED[4],))
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_member_over_size_limit_rejected(self):
        old = s.MAX_MEMBER_BYTES
        s.MAX_MEMBER_BYTES = 8
        try:
            self.build()
            with self.assertRaises(s.ReportError):
                self.run_report()
        finally:
            s.MAX_MEMBER_BYTES = old

    # -- domain / nonfinite ------------------------------------------------------
    def test_nonfinite_target_rejected(self):
        tgt = targets()
        tgt['burst_interval_mean'] = float('nan')
        self.build(default_members(tgt=tgt))
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_invalid_log_domain_rejected(self):
        self.build(default_members(cands=[candidate(1, {'interval': -1.0}, ['joint'])]))
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_invalid_divisor_rejected(self):
        members = default_members()
        members[s.REQUIRED[3]]['limits']['timing_ratio'] = 1.0
        self.build(members)
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_negative_morphology_rejected(self):
        self.build(default_members(cands=[candidate(1, {'burst_numsubpeaks_mean': -1.0}, ['joint'])]))
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_missing_feature_value_rejected(self):
        bad = candidate(1, {}, ['joint'])
        bad[COL['interval']] = None
        self.build(default_members(cands=[bad]))
        with self.assertRaises(s.ReportError):
            self.run_report()

    # -- score mismatch ----------------------------------------------------------
    def test_saved_score_mismatch_rejected(self):
        bad = candidate(1, {'interval': 1.5}, ['joint'])
        bad['worst_joint_error'] = 999.0
        self.build(default_members(cands=[bad]))
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_undefined_worst_joint_accepted_for_timing_only(self):
        row = candidate(1, {'interval': 1.5}, ['timing'])
        row['worst_joint_error'] = None
        self.build(default_members(cands=[row]))
        ev = self.run_report()
        self.assertEqual(ev['shortlist_calculations_this_script']['best_timing_saved'][0]['row_id'], 1)
        self.assertEqual(ev['shortlist_calculations_this_script']['best_timing_saved'][0]['failed_primary'], ['interval'])

    # -- output directory refusal ------------------------------------------------
    def test_existing_output_directory_refused(self):
        self.build()
        os.makedirs(self.out)
        with self.assertRaises(s.ReportError):
            self.run_report()
        self.assertEqual(os.listdir(self.out), [])

    # -- provenance --------------------------------------------------------------
    def test_missing_provenance_rejected(self):
        members = default_members()
        del members[s.REQUIRED[5]]
        self.build(members)
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_empty_comparison_does_not_upgrade_provenance(self):
        self.build(default_members(comparison={}))
        ev = self.run_report()
        self.assertTrue(ev['provenance']['demo2_and_heldout_settings_equal'])
        self.assertFalse(ev['provenance']['training_configuration_provenance_verified'])

    def test_missing_provenance_flag_defaults_false(self):
        members = default_members()
        members[s.REQUIRED[0]].pop('training_configuration_provenance_verified')
        self.build(members)
        ev = self.run_report()
        self.assertFalse(ev['provenance']['training_configuration_provenance_verified'])

    # -- failed source run -------------------------------------------------------
    def test_failed_source_run_rejected(self):
        self.build(default_members(status={'state': 'failed'}))
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_completed_with_nonzero_exit_rejected(self):
        self.build(default_members(status={'state': 'completed_for_review', 'exit_code': 1}))
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_completed_with_changed_inputs_rejected(self):
        status = {'state': 'completed_for_review', 'exit_code': 0,
                  'changed_inputs': ['/data/training.zip']}
        self.build(default_members(status=status))
        with self.assertRaises(s.ReportError):
            self.run_report()

    def test_completed_with_exception_rejected(self):
        status = {'state': 'completed_for_review', 'exit_code': 0,
                  'changed_inputs': [], 'exception': 'boom'}
        self.build(default_members(status=status))
        with self.assertRaises(s.ReportError):
            self.run_report()

    # -- per-feature pass levels in the CSV --------------------------------------
    def test_csv_pass_levels_distinct_for_morphology(self):
        cands = [
            candidate(1, {'burst_numsubpeaks_mean': 2.9}, ['joint']),
            candidate(2, {'burst_numsubpeaks_mean': 3.2}, ['joint']),
        ]
        self.build(default_members(cands=cands))
        self.run_report()
        with open(os.path.join(self.out, 'candidate_gaps.csv'), encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
        subset = [row for row in rows if row['feature'] == 'burst_numsubpeaks_mean']
        observed = [(row['row_id'], row['normalized_error'], row['pass_strict'],
                     row['pass_primary'], row['pass_lenient']) for row in subset]
        self.assertEqual([item[0] for item in observed], ['1', '2'])
        self.assertTrue(math.isclose(float(observed[0][1]), 0.9, rel_tol=1e-9))
        self.assertTrue(math.isclose(float(observed[1][1]), 1.2, rel_tol=1e-9))
        self.assertEqual(observed[0][2:], ('False', 'True', 'True'))
        self.assertEqual(observed[1][2:], ('False', 'False', 'True'))

    # -- source archive unchanged ------------------------------------------------
    def test_source_archive_unchanged(self):
        self.build()
        before = sha(self.archive)
        self.run_report()
        after = sha(self.archive)
        self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
