import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import decode

class DecodingTests(unittest.TestCase):
    def test_body_precedence_and_equal_threshold(self):
        values = np.array([[0., -.3], [-.01, 1.], [.01, .5], [.01, -.5]])
        np.testing.assert_array_equal(decode(values, 0., [0., .5]), [4, 4, 3, 1])

    def test_non_increasing_levels_rejected(self):
        with self.assertRaises(ValueError):
            decode(np.zeros((1, 2)), 0., [0., 0.])

if __name__ == "__main__":
    unittest.main()
