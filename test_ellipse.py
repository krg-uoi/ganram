import unittest

import numpy as np
import pandas as pd

from modeling import confidence_ellipse_props


class TestEllipse(unittest.TestCase):
    def test_rotated_scores(self):
        # Orthogonal directions (2,1) and (-1,2), with a 2:1 axis ratio.
        x = pd.Series([7, -1, 2, 4])
        y = pd.Series([1, -3, 1, -3])
        center, major, minor, angle = confidence_ellipse_props(x=x, y=y, conf=0.95)
        np.testing.assert_allclose(center, [3, -1])
        np.testing.assert_allclose([major, minor],
                                   2 * np.sqrt(5.991464547 * np.array([40, 10]) / 3))
        self.assertAlmostEqual(angle % 180, 26.565051177)
        self.assertLess(confidence_ellipse_props(x, y, 0.5)[1], major)

    def test_invalid_inputs(self):
        for y, conf in [([1], .95), ([1, 2, 3], .95), ([1, np.nan, 0], .95),
                        ([1, 0, 1], 0), ([1, 0, 1], 1)]:
            with self.assertRaises(ValueError):
                confidence_ellipse_props([1, 2, 3], y, conf)
