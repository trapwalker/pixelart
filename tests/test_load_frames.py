import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pixaver.frames import load_frames


class TestLoadFrames(unittest.TestCase):
    def test_load_png_sequence_from_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            frame1 = np.array([[[255, 0, 0]]], dtype=np.uint8)
            frame2 = np.array([[[0, 255, 0]]], dtype=np.uint8)
            Image.fromarray(frame1, mode="RGB").save(d / "0001.png")
            Image.fromarray(frame2, mode="RGB").save(d / "0002.png")

            frames = load_frames(str(d))

            self.assertEqual(len(frames), 2)
            self.assertEqual(frames[0].shape, (1, 1, 3))
            self.assertTrue(np.array_equal(frames[0], frame1))
            self.assertTrue(np.array_equal(frames[1], frame2))

    def test_load_png_sequence_from_glob(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            frame = np.array([[[10, 20, 30]]], dtype=np.uint8)
            Image.fromarray(frame, mode="RGB").save(d / "a.png")
            Image.fromarray(frame, mode="RGB").save(d / "b.png")

            frames = load_frames(str(d / "*.png"))

            self.assertEqual(len(frames), 2)
            self.assertTrue(np.array_equal(frames[0], frame))

    def test_load_gif(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.gif"
            frame1 = np.array([[[255, 0, 0]]], dtype=np.uint8)
            frame2 = np.array([[[0, 0, 255]]], dtype=np.uint8)

            img1 = Image.fromarray(frame1, mode="RGB")
            img2 = Image.fromarray(frame2, mode="RGB")
            img1.save(path, save_all=True, append_images=[img2], loop=0, duration=100)

            frames = load_frames(str(path))

            self.assertEqual(len(frames), 2)
            self.assertEqual(frames[0].shape, (1, 1, 3))

    def test_load_mp4(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(path), fourcc, 1.0, (2, 2))
            if not writer.isOpened():
                self.skipTest("MP4 writer not available")

            try:
                frame1 = np.zeros((2, 2, 3), dtype=np.uint8)
                frame2 = np.full((2, 2, 3), 255, dtype=np.uint8)
                writer.write(cv2.cvtColor(frame1, cv2.COLOR_RGB2BGR))
                writer.write(cv2.cvtColor(frame2, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()

            frames = load_frames(str(path))

            self.assertEqual(len(frames), 2)
            self.assertEqual(frames[0].shape, (2, 2, 3))
            self.assertEqual(frames[0].dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
