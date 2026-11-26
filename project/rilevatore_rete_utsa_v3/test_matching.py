import json
import unittest
from pathlib import Path
import matching as m


def det(a, b, p=None):
    return dict(start_s=a, end_s=b, peak_s=(a + b) / 2 if p is None else p)


def pt(p):
    return dict(start_s=p, end_s=p, peak_s=p)


W = dict(start_s=0., end_s=20.)


class MatchingTests(unittest.TestCase):
    def cats(self, window, dets):
        return m.match_window(window, dets)['categories']

    def test_matched_missed_extra(self):
        w = dict(W, events=[{'peak_s': 5.}, {'peak_s': 10.}])
        c = self.cats(w, [det(4.8, 5.4), det(14., 14.5)])
        self.assertEqual(c, {'matched': 1, 'missed': 1, 'extra': 1})

    def test_point_tolerance(self):
        w = dict(W, events=[{'peak_s': 5.}])
        self.assertEqual(self.cats(w, [pt(5.45)]), {'matched': 1})
        self.assertEqual(self.cats(w, [pt(5.6)]), {'missed': 1, 'extra': 1})

    def test_merged_and_ambiguous_pair(self):
        w = dict(W, events=[{'peak_s': 5.}, {'peak_s': 5.7}])
        self.assertEqual(self.cats(w, [det(4.8, 5.9)]), {'matched': 1, 'merged': 1})
        w = dict(W, events=[{'peak_s': 5., 'group': 'g'}, {'peak_s': 5.7, 'group': 'g'}])
        self.assertEqual(self.cats(w, [det(4.8, 5.9)]), {'matched': 1, 'merged_ambiguous': 1})

    def test_split(self):
        w = dict(W, events=[{'peak_s': 5.}])
        self.assertEqual(self.cats(w, [det(4.8, 5.0), det(5.1, 5.3)]), {'matched': 1, 'split': 1})

    def test_edges_and_uncertain(self):
        w = dict(W, events=[{'peak_s': .2, 'censored': True}, {'peak_s': None, 'censored': True}],
                 uncertain_regions=[[12., 13.]])
        c = self.cats(w, [det(19.8, 20.5), det(12.2, 12.6)])
        self.assertEqual(c, {'missed_edge': 1, 'unlocated': 1, 'extra_edge': 1, 'extra_uncertain': 1})

    def test_count_only_and_outside_window(self):
        w = dict(start_s=81., end_s=84., count=3, count_only=True)
        r = m.match_window(w, [pt(81.5), pt(82.5), pt(90.)])
        self.assertTrue(r['count_only'])
        self.assertEqual((r['detected'], r['count_difference']), (2, -1))

    def test_one_to_one_closest_first(self):
        w = dict(W, events=[{'peak_s': 5.}, {'peak_s': 5.4}])
        r = m.match_window(w, [pt(5.35), pt(4.9)])
        self.assertEqual(r['categories'], {'matched': 2})

    def test_development_annotations_file(self):
        data = json.loads((Path(__file__).parent / 'annotations_dev.json').read_text(encoding='utf-8'))
        ids = [w['window_id'] for w in data['windows']]
        self.assertEqual(len(ids), 37)
        self.assertEqual(len(set(ids)), 37)
        for w in data['windows']:
            self.assertLess(w['start_s'], w['end_s'])
            if not w.get('count_only'):
                groups = {}
                for e in w['events']:
                    if e.get('group'):
                        groups[e['group']] = groups.get(e['group'], 0) + 1
                merged = len(w['events']) - sum(n - 1 for n in groups.values())
                # una coppia "group" puo' essere contata come uno o due eventi dal revisore
                self.assertIn(w['count'], {len(w['events']), merged})
                for e in w['events']:
                    if e['peak_s'] is not None:
                        self.assertTrue(w['start_s'] <= e['peak_s'] <= w['end_s'])


if __name__ == '__main__':
    unittest.main()
