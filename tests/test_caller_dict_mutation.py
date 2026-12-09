import json
import logging

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from faster_whisper import BatchedInferencePipeline, WhisperModel


def test_whisper_model_does_not_mutate_files_dict():
    files = {
        "config.json": json.dumps(
            {"lang_ids": [], "suppress_ids": [], "suppress_ids_begin": 0}
        ).encode(),
        "tokenizer.json": b"{}",
        "preprocessor_config.json": b"{}",
        "model.bin": b"",
    }
    original = dict(files)

    with patch(
        "faster_whisper.transcribe.ctranslate2.models.Whisper"
    ) as whisper_cls, patch(
        "faster_whisper.transcribe.tokenizers.Tokenizer.from_buffer"
    ):
        WhisperModel("in-memory-model", files=files)

    assert files == original
    # The tokenizer/preprocessor entries are still withheld from CTranslate2.
    passed_files = whisper_cls.call_args.kwargs["files"]
    assert "tokenizer.json" not in passed_files
    assert "preprocessor_config.json" not in passed_files
    assert "model.bin" in passed_files


def test_batched_transcribe_does_not_mutate_vad_parameters_dict():
    vad_parameters = {"threshold": 0.5, "max_speech_duration_s": 5}
    original = dict(vad_parameters)
    captured = {}

    def fake_get_speech_timestamps(audio, vad_options):
        captured["vad_options"] = vad_options
        return []

    model = SimpleNamespace(
        feature_extractor=SimpleNamespace(sampling_rate=16000, chunk_length=30),
        logger=logging.getLogger(__name__),
        model=SimpleNamespace(is_multilingual=True),
        hf_tokenizer=object(),
    )
    pipeline = BatchedInferencePipeline(model=model)

    with patch(
        "faster_whisper.transcribe.get_speech_timestamps",
        side_effect=fake_get_speech_timestamps,
    ), patch("faster_whisper.transcribe.Tokenizer", return_value=MagicMock()):
        pipeline.transcribe(
            np.zeros(16000, dtype=np.float32),
            language="en",
            vad_parameters=vad_parameters,
            suppress_tokens=[],
        )

    assert vad_parameters == original
    # The batched pipeline still overrides the maximum speech duration.
    assert captured["vad_options"].max_speech_duration_s == 30
