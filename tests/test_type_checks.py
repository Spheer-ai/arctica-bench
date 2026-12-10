"""The runtime type checks installed in `conftest.py` are active."""

import numpy as np
import pytest
import xarray as xr
from beartype.door import is_bearable
from beartype.roar import BeartypeCallHintViolation

from arctica_bench.benchmarks import MockBenchmark
from arctica_bench.heads import MockHead
from arctica_bench.schemas import Samples


def test_rejects_pixels_without_label():
    pixels = xr.DataArray(
        np.zeros((4, 2)), dims=("pixel", "band"), coords={"sample": ("pixel", np.arange(4))}
    )
    with pytest.raises(BeartypeCallHintViolation):
        MockHead().fit(pixels)


def test_rejects_wrong_ndim():
    with pytest.raises(BeartypeCallHintViolation):
        MockHead()._fit(np.zeros(4), np.zeros(4))


def test_rejects_wrong_dtype():
    with pytest.raises(BeartypeCallHintViolation):
        MockHead()._fit(np.zeros((4, 2), dtype=np.int64), np.zeros(4))


def test_samples_schema():
    samples = MockBenchmark(n_samples=5).samples()
    assert is_bearable(samples, Samples)
    assert not is_bearable(samples.drop(columns="split"), Samples)
