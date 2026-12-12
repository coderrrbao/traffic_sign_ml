import unittest

import numpy as np

from src.api.pipeline import TrafficSignPipeline
from src.preprocessing.hog import (
    COLOR_HOG_FEATURE_COUNT,
    extract_color_hog_feature,
)


class ColorHogFeatureTests(unittest.TestCase):
    def test_extracts_separate_hog_descriptors_for_three_channels(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[:, 16:, 0] = 255
        image[16:, :, 1] = 255

        features = extract_color_hog_feature(image)

        self.assertEqual(features.shape, (COLOR_HOG_FEATURE_COUNT,))
        self.assertFalse(np.array_equal(features[:324], features[324:648]))
        self.assertTrue(np.all(features[648:] == 0))

    def test_rejects_grayscale_input(self):
        with self.assertRaises(ValueError):
            extract_color_hog_feature(np.zeros((32, 32), dtype=np.uint8))

    def test_margin_confidence_returns_probability_like_score(self):
        scores = np.asarray(
            [0.1, 2.0, 1.0] + [0.0] * 40,
            dtype=np.float64,
        )

        confidence = TrafficSignPipeline._margin_confidence(scores, class_id=1)

        self.assertGreater(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)


if __name__ == '__main__':
    unittest.main()
