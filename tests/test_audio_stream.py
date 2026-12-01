import io

import av
import numpy as np
import pytest

from faster_whisper.audio import decode_audio


def test_decode_audio_rejects_a_video_without_audio():
    video = io.BytesIO()
    with av.open(video, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=1)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(
            np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24"
        )
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    video.seek(0)

    with pytest.raises(ValueError, match="Input contains no audio stream"):
        decode_audio(video)
