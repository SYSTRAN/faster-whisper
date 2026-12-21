import numpy as np
import pytest

from faster_whisper.feature_extractor import FeatureExtractor


def test_stft_honors_onesided_false_for_real_input():
    x = np.arange(400, dtype=np.float32)
    out = FeatureExtractor.stft(x, n_fft=400, onesided=False, return_complex=True)
    assert out.shape == (400, 5)


def test_stft_supports_complex_window_and_rejects_onesided():
    x = np.arange(400, dtype=np.float32)
    cwin = np.ones(400, dtype=np.complex64) * 1j

    out = FeatureExtractor.stft(x, n_fft=400, window=cwin, return_complex=True)
    assert out.shape == (400, 5)
    assert np.iscomplexobj(out)

    with pytest.raises(ValueError, match="onesided"):
        FeatureExtractor.stft(
            x, n_fft=400, window=cwin, onesided=True, return_complex=True
        )
