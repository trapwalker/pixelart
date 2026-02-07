import unittest

import numpy as np

from pixaver.colors import extract_background


class TestBackground(unittest.TestCase):
    def test_extract_background_mode(self):
        f1 = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        f2 = np.array([[1, 2], [3, 5]], dtype=np.uint8)
        f3 = np.array([[1, 9], [3, 4]], dtype=np.uint8)

        bg = extract_background([f1, f2, f3])

        expected = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        self.assertTrue(np.array_equal(bg, expected))


if __name__ == "__main__":
    unittest.main()
