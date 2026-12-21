from unittest.mock import Mock

import numpy as np
import pytest

from faster_whisper import audio


@pytest.mark.parametrize("major_version", [17, 18])
def test_resampler_collection(monkeypatch, jfk_path, major_version):
    gc = Mock()
    monkeypatch.setattr(audio, "gc", gc)
    monkeypatch.setattr(audio, "_AV_MAJOR_VERSION", major_version)

    samples = audio.decode_audio(jfk_path)

    assert samples.dtype == np.float32
    assert samples.size > 0
    assert gc.collect.call_count == (1 if major_version < 18 else 0)
