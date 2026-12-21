import numpy as np
import pytest

from faster_whisper import decode_audio
from faster_whisper import vad
from faster_whisper.vad import get_speech_timestamps

WINDOW = 512


def _fake_vad_model(probs):
    def model(audio):
        out = np.full(len(audio) // WINDOW, 0.1, dtype=np.float32)
        out[: len(probs)] = probs
        return out

    return model


@pytest.mark.parametrize("use_max_poss_sil_at_max_speech", [False, True])
def test_max_speech_split_keeps_pause_in_progress(
    monkeypatch, use_max_poss_sil_at_max_speech
):
    # 32 ms windows: speech, a short pause (earlier silence to split at),
    # speech up to the max_speech_duration_s split, then a 192 ms pause that
    # is already in progress when the split happens.
    probs = np.array(
        [0.9] * 10 + [0.1] * 5 + [0.9] * 15 + [0.1] * 6 + [0.9] * 10 + [0.1] * 14,
        dtype=np.float32,
    )
    monkeypatch.setattr(vad, "get_vad_model", lambda: _fake_vad_model(probs))

    spans = get_speech_timestamps(
        np.zeros(len(probs) * WINDOW, dtype=np.float32),
        max_speech_duration_s=1,
        min_silence_duration_ms=160,
        speech_pad_ms=0,
        use_max_poss_sil_at_max_speech=use_max_poss_sil_at_max_speech,
    )

    assert [(s["start"], s["end"]) for s in spans] == [
        (0, 10 * WINDOW),
        (15 * WINDOW, 30 * WINDOW),
        (36 * WINDOW, 46 * WINDOW),
    ]


def test_max_speech_split_keeps_pause_in_progress_audio(physcisworks_path):
    # https://github.com/SYSTRAN/faster-whisper/issues/1774
    audio = decode_audio(physcisworks_path)
    spans = get_speech_timestamps(
        audio, max_speech_duration_s=3, min_silence_duration_ms=160, speech_pad_ms=0
    )

    assert [
        (s["start"], s["end"])
        for s in spans
        if s["start"] >= 947712 and s["end"] <= 973824
    ] == [(947712, 963072), (966144, 973824)]
