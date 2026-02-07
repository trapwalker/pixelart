import unittest

import numpy as np

from pixaver.colors import apply_palette, build_palette


class TestPalette(unittest.TestCase):
    def test_build_palette_exact(self):
        frame = np.array(
            [
                [[0, 0, 0], [255, 0, 0]],
                [[0, 255, 0], [0, 0, 255]],
            ],
            dtype=np.uint8,
        )
        palette = build_palette([frame], max_colors=8)

        self.assertEqual(len(palette), 4)
        self.assertIn((0, 0, 0), palette)
        self.assertIn((255, 0, 0), palette)
        self.assertIn((0, 255, 0), palette)
        self.assertIn((0, 0, 255), palette)

        indexed = apply_palette([frame], palette)[0]
        self.assertEqual(indexed.dtype, np.uint8)
        reconstructed = np.array([palette[i] for i in indexed.flatten()], dtype=np.uint8)
        reconstructed = reconstructed.reshape(frame.shape)
        self.assertTrue(np.array_equal(reconstructed, frame))

    def test_build_palette_quantized_size(self):
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        palette = build_palette([frame], max_colors=8)
        self.assertLessEqual(len(palette), 8)


if __name__ == "__main__":
    unittest.main()
