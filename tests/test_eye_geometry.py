import unittest
from src.eye_geometry import eye_aspect_ratio


class EyeAspectRatioTests(unittest.TestCase):
    def test_open_eye(self):
        self.assertAlmostEqual(eye_aspect_ratio([
            (0, 0), (1, 1), (3, 1), (4, 0), (3, -1), (1, -1)
        ]), 0.5)

    def test_closed_eye(self):
        self.assertEqual(eye_aspect_ratio([
            (0, 0), (1, 0), (3, 0), (4, 0), (3, 0), (1, 0)
        ]), 0)

    def test_degenerate_eye(self):
        self.assertEqual(eye_aspect_ratio([(0, 0)] * 6), 0)

    def test_invalid_landmarks(self):
        with self.assertRaises(ValueError):
            eye_aspect_ratio([(0, 0)])


if __name__ == "__main__":
    unittest.main()
