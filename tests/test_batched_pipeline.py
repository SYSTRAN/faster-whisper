from types import SimpleNamespace

import numpy as np

from faster_whisper.transcribe import (
    BatchedInferencePipeline,
    TranscriptionOptions,
    WhisperModel,
)

PREFIX_TOKEN = 999
HOTWORDS_TOKEN = 888


class _FakeTokenizer:
    language = 2
    sot_prev = 4
    sot_sequence = [1, 2, 3]
    no_timestamps = 5
    timestamp_begin = 6

    def encode(self, text):
        return [100]


class _FakeInnerModel:
    is_multilingual = False

    def __init__(self):
        self.prompts = None

    def generate(self, encoder_output, prompts, **kwargs):
        self.prompts = prompts
        result = SimpleNamespace(
            sequences_ids=[[10, 11]], scores=[-1.0], no_speech_prob=0.1
        )
        return [result for _ in prompts]


class _FakeModel:
    max_length = 448

    def __init__(self):
        self.model = _FakeInnerModel()
        self.prompt_kwargs = []

    def get_prompt(
        self,
        tokenizer,
        previous_tokens,
        without_timestamps=False,
        prefix=None,
        hotwords=None,
    ):
        self.prompt_kwargs.append(
            {
                "previous_tokens": previous_tokens,
                "without_timestamps": without_timestamps,
                "prefix": prefix,
                "hotwords": hotwords,
            }
        )
        prompt = [1, 2, 3]
        if hotwords and not prefix:
            prompt.append(HOTWORDS_TOKEN)
        if prefix:
            prompt.append(PREFIX_TOKEN)
        return prompt

    def encode(self, features):
        return "encoder_output"


def _options(prefix, hotwords=None, without_timestamps=True):
    return TranscriptionOptions(
        beam_size=5,
        best_of=5,
        patience=1,
        length_penalty=1,
        repetition_penalty=1,
        no_repeat_ngram_size=0,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        condition_on_previous_text=False,
        prompt_reset_on_temperature=0.5,
        temperatures=[0.0],
        initial_prompt=None,
        prefix=prefix,
        suppress_blank=True,
        suppress_tokens=[],
        without_timestamps=without_timestamps,
        max_initial_timestamp=0.0,
        word_timestamps=False,
        prepend_punctuations="",
        append_punctuations="",
        multilingual=False,
        max_new_tokens=None,
        clip_timestamps=None,
        hallucination_silence_threshold=None,
        hotwords=hotwords,
    )


def test_batched_prefix_only_on_first_chunk_of_first_batch():
    model = _FakeModel()
    pipeline = BatchedInferencePipeline(model=model)
    features = np.zeros((3, 80, 10), dtype=np.float32)

    pipeline.generate_segment_batched(
        features,
        _FakeTokenizer(),
        _options(prefix="Hello prefix", hotwords="hint"),
        is_first_batch=True,
    )

    # Matching WhisperModel.transcribe, the prefix forces only the opening
    # chunk; later chunks get no prefix and keep their hotwords.
    assert model.model.prompts == [
        [1, 2, 3, PREFIX_TOKEN],
        [1, 2, 3, HOTWORDS_TOKEN],
        [1, 2, 3, HOTWORDS_TOKEN],
    ]


def test_batched_prefix_absent_from_later_batches():
    model = _FakeModel()
    pipeline = BatchedInferencePipeline(model=model)
    features = np.zeros((2, 80, 10), dtype=np.float32)

    pipeline.generate_segment_batched(
        features,
        _FakeTokenizer(),
        _options(prefix="Hello prefix", hotwords="hint"),
        is_first_batch=False,
    )

    assert model.model.prompts == [
        [1, 2, 3, HOTWORDS_TOKEN],
        [1, 2, 3, HOTWORDS_TOKEN],
    ]
    assert all(kwargs["prefix"] is None for kwargs in model.prompt_kwargs)


def test_batched_pipeline_without_prefix():
    model = _FakeModel()
    pipeline = BatchedInferencePipeline(model=model)
    features = np.zeros((1, 80, 10), dtype=np.float32)

    pipeline.generate_segment_batched(features, _FakeTokenizer(), _options(prefix=None))

    assert model.prompt_kwargs[0]["prefix"] is None
    assert model.model.prompts == [[1, 2, 3]]


def test_get_prompt_prefix_with_timestamps():
    # The default without_timestamps=False path inserts timestamp_begin
    # before the prefix tokens.
    tokenizer = _FakeTokenizer()
    model = SimpleNamespace(max_length=448)

    prompt = WhisperModel.get_prompt(
        model,
        tokenizer,
        previous_tokens=[],
        without_timestamps=False,
        prefix="Hello prefix",
    )

    assert prompt == [1, 2, 3, tokenizer.timestamp_begin, 100]
