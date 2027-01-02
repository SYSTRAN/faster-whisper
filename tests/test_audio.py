import numpy as np
import pytest

from faster_whisper.audio import pad_or_trim


@pytest.mark.parametrize(
    ("shape", "axis", "length"),
    [
        ((10,), -1, 6),
        ((80, 3500), -1, 3000),
        ((80, 3500), 1, 3000),
        ((4, 12, 8), 1, 5),
        ((2, 6, 4), -2, 0),
    ],
)
def test_pad_or_trim_trims_without_copying(shape, axis, length):
    array = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    trimmed = pad_or_trim(array, length=length, axis=axis)

    expected = array.take(indices=range(length), axis=axis)
    assert trimmed.shape == expected.shape
    assert trimmed.dtype == expected.dtype
    np.testing.assert_array_equal(trimmed, expected)
    root_base = array.base if array.base is not None else array
    assert trimmed.base is root_base
    if trimmed.size > 0:
        assert np.shares_memory(trimmed, array)


@pytest.mark.parametrize(
    ("shape", "axis", "length"),
    [
        ((4,), -1, 10),
        ((80, 2900), -1, 3000),
        ((80, 0), -1, 16),
        ((2, 3, 5), 1, 7),
        ((2, 3, 5), -3, 4),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_pad_or_trim_pads_with_zeros(shape, axis, length, dtype):
    array = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    array_ro = np.asfortranarray(array)
    array_ro.setflags(write=False)

    padded = pad_or_trim(array_ro, length=length, axis=axis)

    pad_widths = [(0, 0)] * array_ro.ndim
    pad_widths[axis] = (0, length - array_ro.shape[axis])
    expected = np.pad(array_ro, pad_widths)

    assert padded.shape == expected.shape
    assert padded.dtype == expected.dtype
    np.testing.assert_array_equal(padded, expected)


def test_pad_or_trim_exact_length_returns_input():
    array = np.ones((80, 3000), dtype=np.float32)
    result = pad_or_trim(array, length=3000, axis=-1)
    assert result is array
