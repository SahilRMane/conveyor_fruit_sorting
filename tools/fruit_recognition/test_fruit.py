import unittest

import numpy as np

from assets import SPLITS, CONFIRM, GRAPE
from evaluate import classify, fit, inspect


class FruitTests(unittest.TestCase):
    def test_group_disjointness(self):
        for split in (SPLITS, CONFIRM, GRAPE):
            self.assertEqual(len(set(sum(split.values(), ()))), 14)
        self.assertFalse(set(CONFIRM['test']) & set(SPLITS['test']))

    def test_abstention_and_one_more_view(self):
        uncertain = ([.99, .01], False)
        result, count = inspect([uncertain, uncertain])
        self.assertEqual((result['action'], count), ('PASS', 1))
        result, count = inspect([uncertain, ([.01, .99], True)])
        self.assertEqual((result['proposed_bin'], count), ('bin_b', 1))
        self.assertFalse(result['physical_pickup_permitted'])

    def test_unknown_rejection(self):
        for margin in (False, True):
            x = np.array([[1., 0.], [0., 1.], [.707, .707]])
            labels = np.array([0, 1, -1])
            model = fit(x[:2], labels[:2], x, labels, margin)
            p, accepted = classify(x, model)
            np.testing.assert_array_equal(accepted, [True, True, False])
            np.testing.assert_array_equal(p.argmax(1)[:2], [0, 1])
