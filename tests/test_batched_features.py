import numpy as np
import pytest

from faster_whisper.feature_extractor import FeatureExtractor


@pytest.mark.parametrize("padding", [160, 0])
def test_batched_features_match_individual_waveforms(padding):
    extractor = FeatureExtractor()
    # The louder signal must not raise the log-Mel floor of the silent one.
    audio = np.zeros((2, 1600), dtype=np.float32)
    audio[0, 800] = 1.0

    expected = np.stack([extractor(row, padding=padding) for row in audio])
    actual = extractor(audio, padding=padding)

    np.testing.assert_allclose(actual, expected, atol=1e-6)
