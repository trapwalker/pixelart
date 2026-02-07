import unittest

import numpy as np

from pixaver.colors import detect_blinking


class TestBlinking(unittest.TestCase):
    def test_detect_blinking_simple(self):
        # 4 frames, 1x2 image
        # Pixel (0,0) blinks 1,2,1,2
        # Pixel (1,0) stable 3
        frames = [
            np.array([[1, 3]], dtype=np.uint8),
            np.array([[2, 3]], dtype=np.uint8),
            np.array([[1, 3]], dtype=np.uint8),
            np.array([[2, 3]], dtype=np.uint8),
        ]
        background = np.array([[1, 3]], dtype=np.uint8)

        mask, records = detect_blinking(frames, background)

        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[0, 1])
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual((rec.x, rec.y), (0, 0))
        self.assertEqual(rec.period, 2)
        self.assertEqual(rec.colors, [1, 2])


if __name__ == "__main__":
    unittest.main()
