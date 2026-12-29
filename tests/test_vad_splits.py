import numpy as np

from faster_whisper import vad


def test_max_speech_split_retains_later_completed_pauses(monkeypatch):
    window = 512
    # All three pauses end before the first limit. Splitting at the longest
    # one leaves only the last pause eligible for the second split.
    probs = np.ones(54, dtype=np.float32)
    probs[4:8] = 0
    probs[10:16] = 0
    probs[22:26] = 0
    audio = np.zeros(len(probs) * window - 1, dtype=np.float32)
    monkeypatch.setattr(vad, "get_vad_model", lambda: lambda audio: probs)

    spans = vad.get_speech_timestamps(audio, max_speech_duration_s=1, speech_pad_ms=0)

    assert spans == [
        {"start": 0, "end": 10 * window},
        {"start": 16 * window, "end": 22 * window},
        {"start": 26 * window, "end": len(audio)},
    ]


def test_max_speech_split_avoids_fragmenting_equal_pauses(monkeypatch):
    window = 512
    # Five speech frames and four silence frames per cycle. Three complete
    # pauses fit before the first limit, with the last one at frames 23-26.
    probs = np.tile(np.r_[np.ones(5), np.zeros(4)], 6)[:-4]
    audio = np.zeros(len(probs) * window - 1, dtype=np.float32)
    monkeypatch.setattr(vad, "get_vad_model", lambda: lambda audio: probs)

    spans = vad.get_speech_timestamps(audio, max_speech_duration_s=1, speech_pad_ms=0)

    assert spans == [
        {"start": 0, "end": 23 * window},
        {"start": 27 * window, "end": len(audio)},
    ]
