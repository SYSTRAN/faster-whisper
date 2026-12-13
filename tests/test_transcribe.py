import inspect
import os

from types import SimpleNamespace

import numpy as np
import pytest

from faster_whisper import BatchedInferencePipeline, WhisperModel, decode_audio
from faster_whisper.transcribe import TranscriptionOptions


def test_supported_languages():
    model = WhisperModel("tiny.en")
    assert model.supported_languages == ["en"]


def test_transcribe(jfk_path):
    model = WhisperModel("tiny")
    segments, info = model.transcribe(jfk_path, word_timestamps=True)
    assert info.all_language_probs is not None

    assert info.language == "en"
    assert info.language_probability > 0.9
    assert info.duration == 11

    # Get top language info from all results, which should match the
    # already existing metadata
    top_lang, top_lang_score = info.all_language_probs[0]
    assert info.language == top_lang
    assert abs(info.language_probability - top_lang_score) < 1e-16

    segments = list(segments)

    assert len(segments) == 1

    segment = segments[0]

    assert segment.text == (
        " And so my fellow Americans, ask not what your country can do for you, "
        "ask what you can do for your country."
    )

    assert segment.text == "".join(word.word for word in segment.words)
    assert segment.start == segment.words[0].start
    assert segment.end == segment.words[-1].end
    batched_model = BatchedInferencePipeline(model=model)
    result, info = batched_model.transcribe(
        jfk_path, word_timestamps=True, vad_filter=False
    )
    assert info.language == "en"
    assert info.language_probability > 0.7
    segments = []
    for segment in result:
        segments.append(
            {"start": segment.start, "end": segment.end, "text": segment.text}
        )

    assert len(segments) == 1
    assert segment.text == (
        " And so my fellow Americans ask not what your country can do for you, "
        "ask what you can do for your country."
    )


def test_batched_transcribe(physcisworks_path):
    model = WhisperModel("tiny")
    batched_model = BatchedInferencePipeline(model=model)
    result, info = batched_model.transcribe(physcisworks_path, batch_size=16)
    assert info.language == "en"
    assert info.language_probability > 0.7
    segments = []
    for segment in result:
        segments.append(
            {"start": segment.start, "end": segment.end, "text": segment.text}
        )
    # number of near 30 sec segments
    assert len(segments) == 6

    result, info = batched_model.transcribe(
        physcisworks_path,
        batch_size=16,
        without_timestamps=False,
        word_timestamps=True,
    )
    segments = []
    for segment in result:
        assert segment.words is not None
        segments.append(
            {"start": segment.start, "end": segment.end, "text": segment.text}
        )
    assert len(segments) > 7


def test_empty_audio():
    audio = np.asarray([], dtype="float32")
    model = WhisperModel("tiny")
    pipeline = BatchedInferencePipeline(model=model)
    assert list(model.transcribe(audio)[0]) == []
    assert list(pipeline.transcribe(audio)[0]) == []
    model.detect_language(audio)


def test_prefix_with_timestamps(jfk_path):
    model = WhisperModel("tiny")
    segments, _ = model.transcribe(jfk_path, prefix="And so my fellow Americans")
    segments = list(segments)

    assert len(segments) == 1

    segment = segments[0]

    assert segment.text == (
        " And so my fellow Americans, ask not what your country can do for you, "
        "ask what you can do for your country."
    )

    assert segment.start == 0
    assert 10 < segment.end <= 11


def test_vad(jfk_path):
    model = WhisperModel("tiny")
    segments, info = model.transcribe(
        jfk_path,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200),
    )
    segments = list(segments)

    assert len(segments) == 1
    segment = segments[0]

    assert segment.text == (
        " And so my fellow Americans ask not what your country can do for you, "
        "ask what you can do for your country."
    )

    assert 0 < segment.start < 1
    assert 10 < segment.end < 11

    assert info.vad_options.min_silence_duration_ms == 500
    assert info.vad_options.speech_pad_ms == 200


def test_stereo_diarization(data_dir):
    model = WhisperModel("tiny")

    audio_path = os.path.join(data_dir, "stereo_diarization.wav")
    left, right = decode_audio(audio_path, split_stereo=True)

    segments, _ = model.transcribe(left)
    transcription = "".join(segment.text for segment in segments).strip()
    assert transcription == (
        "He began a confused complaint against the wizard, "
        "who had vanished behind the curtain on the left."
    )

    segments, _ = model.transcribe(right)
    transcription = "".join(segment.text for segment in segments).strip()
    assert transcription == "The horizon seems extremely distant."


def test_multilingual_transcription(data_dir):
    model = WhisperModel("tiny")
    pipeline = BatchedInferencePipeline(model)

    audio_path = os.path.join(data_dir, "multilingual.mp3")
    audio = decode_audio(audio_path)

    segments, info = model.transcribe(
        audio,
        multilingual=True,
        without_timestamps=True,
        condition_on_previous_text=False,
    )
    segments = list(segments)

    assert (
        segments[0].text
        == " Permission is hereby granted, free of charge, to any person obtaining a copy of the"
        " software and associated documentation files to deal in the software without restriction,"
        " including without limitation the rights to use, copy, modify, merge, publish, distribute"
        ", sublicence, and or cell copies of the software, and to permit persons to whom the "
        "software is furnished to do so, subject to the following conditions. The above copyright"
        " notice and this permission notice, shall be included in all copies or substantial "
        "portions of the software."
    )

    assert (
        segments[1].text
        == " Jedem, der dieses Software und die dazu gehöregen Dokumentationsdatein erhält, wird "
        "hiermit unengeltlich die Genehmigung erteilt, wird der Software und eingeschränkt zu "
        "verfahren. Dies umfasst insbesondere das Recht, die Software zu verwenden, zu "
        "vervielfältigen, zu modifizieren, zu Samenzofügen, zu veröffentlichen, zu verteilen, "
        "unterzulizenzieren und oder kopieren der Software zu verkaufen und diese Rechte "
        "unterfolgen den Bedingungen anderen zu übertragen."
    )

    segments, info = pipeline.transcribe(audio, multilingual=True)
    segments = list(segments)

    assert (
        segments[0].text
        == " Permission is hereby granted, free of charge, to any person obtaining a copy of the"
        " software and associated documentation files to deal in the software without restriction,"
        " including without limitation the rights to use, copy, modify, merge, publish, distribute"
        ", sublicence, and or cell copies of the software, and to permit persons to whom the "
        "software is furnished to do so, subject to the following conditions. The above copyright"
        " notice and this permission notice, shall be included in all copies or substantial "
        "portions of the software."
    )
    assert (
        "Dokumentationsdatein erhält, wird hiermit unengeltlich die Genehmigung erteilt,"
        " wird der Software und eingeschränkt zu verfahren. Dies umfasst insbesondere das Recht,"
        " die Software zu verwenden, zu vervielfältigen, zu modifizieren"
        in segments[1].text
    )


def test_hotwords(data_dir):
    model = WhisperModel("tiny")
    pipeline = BatchedInferencePipeline(model)

    audio_path = os.path.join(data_dir, "hotwords.mp3")
    audio = decode_audio(audio_path)

    segments, info = model.transcribe(audio, hotwords="ComfyUI")
    segments = list(segments)

    assert "ComfyUI" in segments[0].text
    assert info.transcription_options.hotwords == "ComfyUI"

    segments, info = pipeline.transcribe(audio, hotwords="ComfyUI")
    segments = list(segments)

    assert "ComfyUI" in segments[0].text
    assert info.transcription_options.hotwords == "ComfyUI"


def test_transcribe_signature():
    model_transcribe_args = set(inspect.getargs(WhisperModel.transcribe.__code__).args)
    pipeline_transcribe_args = set(
        inspect.getargs(BatchedInferencePipeline.transcribe.__code__).args
    )
    pipeline_transcribe_args.remove("batch_size")

    assert model_transcribe_args == pipeline_transcribe_args


def test_monotonic_timestamps(physcisworks_path):
    model = WhisperModel("base")
    pipeline = BatchedInferencePipeline(model=model)

    segments, info = model.transcribe(physcisworks_path, word_timestamps=True)
    segments = list(segments)

    for i in range(len(segments) - 1):
        assert segments[i].start <= segments[i].end
        assert segments[i].end <= segments[i + 1].start
        for word in segments[i].words:
            assert word.start <= word.end
            assert word.end <= segments[i].end
    assert segments[-1].end <= info.duration

    segments, info = pipeline.transcribe(physcisworks_path, word_timestamps=True)
    segments = list(segments)

    for i in range(len(segments) - 1):
        assert segments[i].start <= segments[i].end
        assert segments[i].end <= segments[i + 1].start
        for word in segments[i].words:
            assert word.start <= word.end
            assert word.end <= segments[i].end
    assert segments[-1].end <= info.duration


def test_cliptimestamps_segments(jfk_path):
    model = WhisperModel("tiny")
    pipeline = BatchedInferencePipeline(model=model)

    audio = decode_audio(jfk_path)
    audio = np.concatenate([audio, audio])
    clip_timestamps = [{"start": 0.0, "end": 11.0}, {"start": 11.0, "end": 22.0}]

    segments, info = pipeline.transcribe(audio, clip_timestamps=clip_timestamps)
    segments = list(segments)

    assert len(segments) == 2
    for segment, clip in zip(segments, clip_timestamps):
        assert segment.start == clip["start"]
        assert segment.end == clip["end"]
        assert segment.text == (
            " And so my fellow Americans ask not what your country can do for you, "
            "ask what you can do for your country."
        )


def test_cliptimestamps_timings(physcisworks_path):
    model = WhisperModel("tiny")
    pipeline = BatchedInferencePipeline(model=model)

    audio = decode_audio(physcisworks_path)
    clip_timestamps = [{"start": 0.0, "end": 5.0}, {"start": 6.0, "end": 15.0}]
    transcripts = [
        " Now I want to return to the conservation of mechanical energy.",
        (
            " I have here a pendulum. I have an object that weighs 15 kilograms"
            " and I can lift it up one meter, which I have done now."
        ),
    ]
    segments, info = pipeline.transcribe(audio, clip_timestamps=clip_timestamps)
    segments = list(segments)

    assert len(segments) == 2
    for segment, clip, transcript in zip(segments, clip_timestamps, transcripts):
        assert clip["start"] == segment.start
        assert clip["end"] == segment.end
        assert segment.text == transcript


class _DummyTokenizer:
    def __init__(self, multilingual=True):
        self.sot = 50258
        self.language = 50259 if multilingual else None
        self.task = 50359 if multilingual else None
        self.sot_prev = 50361
        self.no_timestamps = 50363
        self.timestamp_begin = 50364
        self._vocab = {}
        self.tokenizer = SimpleNamespace(
            token_to_id=lambda tok: {"<|en|>": 50259, "<|fr|>": 50265}.get(tok)
        )

    @property
    def sot_sequence(self):
        sequence = [self.sot]
        if self.language is not None:
            sequence.append(self.language)
        if self.task is not None:
            sequence.append(self.task)
        return sequence

    def encode(self, text):
        tokens = []
        for piece in text.split():
            if piece not in self._vocab:
                self._vocab[piece] = 100 + len(self._vocab)
            tokens.append(self._vocab[piece])
        return tokens

    def decode(self, tokens):
        return " ".join(str(t) for t in tokens)


def _make_offline_whisper_model(max_length=448):
    model = WhisperModel.__new__(WhisperModel)
    model.max_length = max_length
    model.time_precision = 0.02
    return model


def _ct2_prompt_length(prompt, tokenizer):
    idx = prompt.index(tokenizer.sot)
    while idx < len(prompt) and tokenizer.sot <= prompt[idx] <= tokenizer.no_timestamps:
        idx += 1
    return idx


def test_get_prompt_shared_context_budget():
    model = _make_offline_whisper_model()
    tokenizer = _DummyTokenizer(multilingual=True)
    max_prev = model.max_length // 2 - 1

    # Short inputs fit completely and preserve exact order.
    short_hotwords = "h0 h1 h2"
    short_prev = [1, 2, 3, 4]
    prompt = model.get_prompt(
        tokenizer,
        previous_tokens=short_prev,
        hotwords=short_hotwords,
    )
    assert prompt == (
        [tokenizer.sot_prev]
        + tokenizer.encode(" " + short_hotwords)
        + short_prev
        + tokenizer.sot_sequence
    )

    # Partial overflow keeps all hotwords first and the most recent previous tokens.
    hotwords_100 = " ".join(f"hw{i}" for i in range(100))
    prev_200 = list(range(1000, 1200))
    prompt = model.get_prompt(
        tokenizer,
        previous_tokens=prev_200,
        hotwords=hotwords_100,
    )
    expected_hw = tokenizer.encode(" " + hotwords_100)
    expected_prev = prev_200[-(max_prev - len(expected_hw)) :]
    assert prompt == (
        [tokenizer.sot_prev] + expected_hw + expected_prev + tokenizer.sot_sequence
    )
    assert len(prompt) == 1 + max_prev + len(tokenizer.sot_sequence)

    # Full overflow keeps capped hotwords and drops previous tokens cleanly.
    hotwords_300 = " ".join(f"longhw{i}" for i in range(300))
    prev_300 = list(range(2000, 2300))
    for multilingual in (False, True):
        tok = _DummyTokenizer(multilingual=multilingual)
        expected_hw_tok = tok.encode(" " + hotwords_300)[:max_prev]
        for without_timestamps in (False, True):
            prompt = model.get_prompt(
                tok,
                previous_tokens=prev_300,
                without_timestamps=without_timestamps,
                hotwords=hotwords_300,
            )
            expected = [tok.sot_prev] + expected_hw_tok + tok.sot_sequence
            if without_timestamps:
                expected.append(tok.no_timestamps)
            assert prompt == expected
            assert len(prompt) < model.max_length
            start_step = _ct2_prompt_length(prompt, tok) - 1
            assert min(model.max_length // 2, model.max_length - start_step) > 200

    # Small custom max_length still keeps prompt strictly under max_length.
    tiny_model_6 = _make_offline_whisper_model(max_length=6)
    prompt_6 = tiny_model_6.get_prompt(
        tokenizer,
        previous_tokens=[1, 2, 3],
        without_timestamps=True,
    )
    assert prompt_6 == tokenizer.sot_sequence + [tokenizer.no_timestamps]
    assert len(prompt_6) <= tiny_model_6.max_length - 1

    tiny_model_8 = _make_offline_whisper_model(max_length=8)
    prompt_8 = tiny_model_8.get_prompt(
        tokenizer,
        previous_tokens=[1, 2, 3],
        without_timestamps=True,
    )
    assert prompt_8 == (
        [tokenizer.sot_prev, 2, 3] + tokenizer.sot_sequence + [tokenizer.no_timestamps]
    )
    assert len(prompt_8) <= tiny_model_8.max_length - 1


@pytest.mark.parametrize("multilingual", [False, True])
@pytest.mark.parametrize("without_timestamps", [False, True])
def test_get_prompt_prefix_respects_max_length(multilingual, without_timestamps):
    model = _make_offline_whisper_model()
    tokenizer = _DummyTokenizer(multilingual=multilingual)
    max_prev = model.max_length // 2 - 1
    long_prev = list(range(1000, 1300))
    long_prefix = " ".join(f"p{i}" for i in range(300))
    all_prefix_tokens = tokenizer.encode(" " + long_prefix)

    # Long previous_tokens + long prefix retains maximum safe prefix content.
    prompt = model.get_prompt(
        tokenizer,
        previous_tokens=long_prev,
        without_timestamps=without_timestamps,
        prefix=long_prefix,
    )
    expected_base = (
        [tokenizer.sot_prev] + long_prev[-max_prev:] + tokenizer.sot_sequence
    )
    if without_timestamps:
        expected_base.append(tokenizer.no_timestamps)
    else:
        expected_base.append(tokenizer.timestamp_begin)
    expected_prefix_len = model.max_length - 1 - len(expected_base)
    assert prompt == expected_base + all_prefix_tokens[:expected_prefix_len]
    assert len(prompt) == model.max_length - 1
    prompt_length = _ct2_prompt_length(prompt, tokenizer)
    start_step = prompt_length - 1
    prefix_ids_len = len(prompt) - prompt_length
    decoding_max_length = min(model.max_length // 2, model.max_length - start_step)
    assert decoding_max_length > 0
    assert prefix_ids_len < decoding_max_length

    # Empty previous_tokens + long prefix retains full half-window budget minus 1 step.
    prompt_no_prev = model.get_prompt(
        tokenizer,
        previous_tokens=[],
        without_timestamps=without_timestamps,
        prefix=long_prefix,
    )
    expected_no_prev_base = list(tokenizer.sot_sequence)
    if without_timestamps:
        expected_no_prev_base.append(tokenizer.no_timestamps)
        expected_no_prev_len = model.max_length // 2 - 1
    else:
        expected_no_prev_base.append(tokenizer.timestamp_begin)
        expected_no_prev_len = model.max_length // 2 - 2
    assert (
        prompt_no_prev
        == expected_no_prev_base + all_prefix_tokens[:expected_no_prev_len]
    )
    prompt_length_no_prev = _ct2_prompt_length(prompt_no_prev, tokenizer)
    start_step_no_prev = prompt_length_no_prev - 1
    prefix_ids_len_no_prev = len(prompt_no_prev) - prompt_length_no_prev
    decoding_max_length_no_prev = min(
        model.max_length // 2, model.max_length - start_step_no_prev
    )
    assert prefix_ids_len_no_prev == decoding_max_length_no_prev - 1

    # Hotwords remain ignored when prefix is supplied.
    short_prefix = "p0 p1"
    prompt_with_hw = model.get_prompt(
        tokenizer,
        previous_tokens=[1, 2],
        without_timestamps=without_timestamps,
        prefix=short_prefix,
        hotwords="ignored_hw",
    )
    expected = [tokenizer.sot_prev, 1, 2] + tokenizer.sot_sequence
    if without_timestamps:
        expected.append(tokenizer.no_timestamps)
    else:
        expected.append(tokenizer.timestamp_begin)
    expected.extend(tokenizer.encode(" " + short_prefix))
    assert prompt_with_hw == expected


@pytest.mark.parametrize("multilingual", [False, True])
def test_long_initial_prompt_and_hotwords_leave_decoding_room(multilingual):
    tokenizer = _DummyTokenizer(multilingual=multilingual)
    recorded_prompts = []

    class _FakeCT2Whisper:
        def detect_language(self, encoder_output):
            return [[("<|fr|>", 0.99)]]

        def generate(self, encoder_output, prompts, **kwargs):
            max_length = kwargs["max_length"]
            for prompt in prompts:
                recorded_prompts.append(prompt)
                prompt_length = _ct2_prompt_length(prompt, tokenizer)
                start_step = prompt_length - 1
                if start_step >= 448:
                    raise ValueError("The maximum decoding length must be > 0")
                decoding_max_length = min(max_length // 2, max_length - start_step)
                if decoding_max_length <= 0:
                    raise ValueError("The maximum decoding length must be > 0")
                if decoding_max_length <= 1:
                    # Mirrors CTranslate2 emitting only <|0.00|> when 1 step remains.
                    return [
                        SimpleNamespace(
                            sequences_ids=[[tokenizer.timestamp_begin]],
                            scores=[-0.1],
                            no_speech_prob=0.0,
                        )
                    ]
            return [
                SimpleNamespace(
                    sequences_ids=[[101, 102]],
                    scores=[-0.1],
                    no_speech_prob=0.0,
                )
            ]

    model = _make_offline_whisper_model()
    model.model = _FakeCT2Whisper()
    model.encode = lambda features: features

    long_prompt = " ".join(f"hello{i}" for i in range(300))
    long_hotwords = " ".join(f"world{i}" for i in range(300))
    options = TranscriptionOptions(
        beam_size=1,
        best_of=1,
        patience=1.0,
        length_penalty=1.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        condition_on_previous_text=True,
        prompt_reset_on_temperature=0.5,
        temperatures=[0.0],
        initial_prompt=long_prompt,
        prefix=None,
        suppress_blank=True,
        suppress_tokens=[-1],
        without_timestamps=True,
        max_initial_timestamp=1.0,
        word_timestamps=False,
        prepend_punctuations="",
        append_punctuations="",
        multilingual=multilingual,
        max_new_tokens=None,
        clip_timestamps="0",
        hallucination_silence_threshold=None,
        hotwords=long_hotwords,
    )

    pipeline = BatchedInferencePipeline(model)
    _, outputs = pipeline.generate_segment_batched(
        np.zeros((1, 80, 3000), dtype=np.float32),
        tokenizer,
        options,
    )
    assert outputs[0]["tokens"] == [101, 102]
    if multilingual:
        sot_idx = recorded_prompts[0].index(tokenizer.sot)
        assert recorded_prompts[0][sot_idx + 1] == 50265

    # Explicit max_new_tokens fits cleanly when context shares the half-window budget,
    # and still raises ValueError when prompt + max_new_tokens exceeds model.max_length.
    options.max_new_tokens = 50
    _, outputs = pipeline.generate_segment_batched(
        np.zeros((1, 80, 3000), dtype=np.float32),
        tokenizer,
        options,
    )
    assert outputs[0]["tokens"] == [101, 102]

    options.max_new_tokens = 300
    with pytest.raises(ValueError, match="exceeds the `max_length`"):
        pipeline.generate_segment_batched(
            np.zeros((1, 80, 3000), dtype=np.float32),
            tokenizer,
            options,
        )

    options.max_new_tokens = None
    options.without_timestamps = False
    prompt = model.get_prompt(
        tokenizer,
        previous_tokens=tokenizer.encode(" " + long_prompt),
        without_timestamps=False,
        hotwords=long_hotwords,
    )
    result, _, _, _ = model.generate_with_fallback(
        np.zeros((1, 80, 3000), dtype=np.float32),
        prompt,
        tokenizer,
        options,
    )
    assert result.sequences_ids[0] == [101, 102]
    assert len(recorded_prompts) == 3
    assert all(len(p) < model.max_length for p in recorded_prompts)
