"""Run with: python -m unittest discover -s others/svm -p 'test_*.py'."""
import unittest

import numpy as np

from train_evaluate import (binary_metrics, clean_splits, group_key,
                            normalize, score_value, select_thresholds)


class ProtocolTests(unittest.TestCase):
    def test_normalization_and_variant_group(self):
        self.assertEqual(normalize('  DONG\tWOO LEE  '), 'dong woo lee')
        self.assertEqual(group_key('Jin Sun-kuk'), group_key('Sun-kuk Jín'))
        self.assertEqual(group_key('H. J. Chun'), group_key('Chun H J'))
        self.assertNotEqual(group_key('Li Wei'), group_key('Lee Wee'))
        with self.assertRaises(ValueError):
            normalize('  ')

    def test_clean_splits_removes_test_then_dev_overlap_by_key_or_qid(self):
        def row(name, qid):
            return {'name': name, 'label': 1, 'wikidata_qid': qid}
        test = [row('Jin Sun-kuk', 'QT')]
        dev = [row('Sun-kuk Jin', 'QD'), row('Young Kim', 'QV')]
        train = [row('Jín Sun-kuk', 'QX'), row('Completely Different', 'QT'),
                 row('Kim Young', 'QZ'), row('Other Spelling', 'QV'),
                 row('Min Park', 'QK')]
        clean_train, clean_dev, removed = clean_splits(train, dev, test)
        self.assertEqual(clean_train, [train[-1]])
        self.assertEqual(clean_dev, [dev[-1]])
        self.assertEqual(removed, {'train_removed_against_test': 2,
                                  'train_removed_against_dev': 2,
                                  'dev_removed_against_test': 1})

    def test_score_validation_preserves_zero_and_excludes_missing(self):
        self.assertEqual(score_value(0), 0.0)
        self.assertEqual(score_value(0.5), 0.5)
        for invalid in [None, True, '0.9', -0.1, 1.1, float('nan')]:
            self.assertIsNone(score_value(invalid))

    def test_threshold_selection_handles_ties_and_matches_counts(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.6, 0.6, 0.9])
        selected = select_thresholds(y, scores)
        self.assertEqual(selected['f1'], 0.6)
        self.assertEqual(selected['precision95'], 0.9)
        m = binary_metrics(y, scores, selected['f1'])
        self.assertEqual([m['tn'], m['fp'], m['fn'], m['tp']], [1, 1, 0, 2])
        self.assertAlmostEqual(m['f1'], 0.8)
        self.assertEqual(m['recall'], 1.0)


if __name__ == '__main__':
    unittest.main()
