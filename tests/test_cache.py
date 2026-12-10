import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from test_run import GappyDataset

from arctica_bench.benchmarks import MockBenchmark, Split
from arctica_bench.cache import StaleCacheWarning, cached_subset, samples_fingerprint
from arctica_bench.embeddings import MockEmbeddingDataset
from arctica_bench.heads import MockHead
from arctica_bench.run import MissingEmbeddingsWarning, run
from arctica_bench.schemas import Locations, Pixels


class CountingDataset(MockEmbeddingDataset):
    """The mock, recording how many locations each `subset` call reads, plus an `offset`."""

    def __init__(self) -> None:
        super().__init__(dim=8)
        self.reads: list[int] = []
        self.offset = 0.0

    def subset(self, locations: Locations) -> Pixels:
        self.reads.append(len(locations))
        pixels = super().subset(locations)
        return pixels.copy(data=pixels.values + self.offset)


def test_miss_reads_and_stores_then_hit_reuses(tmp_path: Path):
    dataset, samples = CountingDataset(), MockBenchmark(n_samples=20).samples()
    first = cached_subset(dataset, samples, "mock", tmp_path)
    assert (tmp_path / "mock" / "mock.zarr").is_dir()
    second = cached_subset(dataset, samples, "mock", tmp_path)
    assert dataset.reads == [20, 10]  # all to fill, then the spot check
    xr.testing.assert_identical(first, second)
    np.testing.assert_array_equal(first.attrs["missing_pixels"], second.attrs["missing_pixels"])
    assert not list((tmp_path / "mock").glob(".*tmp*"))  # no temporary store left behind


def test_stale_fingerprint_is_reread_and_overwritten(tmp_path: Path):
    dataset = CountingDataset()
    cached_subset(dataset, MockBenchmark(n_samples=20, seed=1).samples(), "mock", tmp_path)
    other = MockBenchmark(n_samples=30, seed=2).samples()
    pixels = cached_subset(dataset, other, "mock", tmp_path)
    assert dataset.reads == [20, 30]
    assert pixels.sizes["pixel"] == 30
    xr.testing.assert_identical(cached_subset(dataset, other, "mock", tmp_path), pixels)
    assert dataset.reads == [20, 30, 10]


def test_spot_check_catches_changed_embeddings(tmp_path: Path):
    dataset, samples = CountingDataset(), MockBenchmark(n_samples=20).samples()
    cached_subset(dataset, samples, "mock", tmp_path)
    dataset.offset = 1.0  # e.g. reprocessed under the same name
    with pytest.warns(StaleCacheWarning, match="differ"):
        pixels = cached_subset(dataset, samples, "mock", tmp_path)
    assert dataset.reads == [20, 10, 20]  # fill, failed spot check, read again
    np.testing.assert_array_equal(pixels, MockEmbeddingDataset(dim=8).subset(samples) + 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", StaleCacheWarning)
        xr.testing.assert_identical(cached_subset(dataset, samples, "mock", tmp_path), pixels)


def test_spot_check_catches_changed_missing_pixels(tmp_path: Path):
    samples = MockBenchmark().samples()
    cached_subset(GappyDataset([0, 1, 2]), samples, "gappy", tmp_path)
    with pytest.warns(StaleCacheWarning):
        pixels = cached_subset(GappyDataset([]), samples, "gappy", tmp_path, spot_check=200)
    assert pixels.sizes["pixel"] == 200


def test_spot_check_can_be_disabled(tmp_path: Path):
    dataset, samples = CountingDataset(), MockBenchmark(n_samples=20).samples()
    cached_subset(dataset, samples, "mock", tmp_path)
    cached_subset(dataset, samples, "mock", tmp_path, spot_check=0)
    assert dataset.reads == [20]


def test_fingerprint_covers_geometry_and_year_not_split():
    samples = MockBenchmark(n_samples=20).samples()
    base = samples_fingerprint(samples)
    assert samples_fingerprint(samples.copy()) == base
    assert samples_fingerprint(samples.to_crs("EPSG:25832")) != base
    changed = samples.copy()
    changed.loc[0, "year"] = 2021
    assert samples_fingerprint(changed) != base
    # The split doesn't change what is read, so the folds of a cross-validation share an entry.
    flipped = samples.copy()
    flipped.loc[0, "split"] = Split.TRAIN if samples.loc[0, "split"] == Split.TEST else Split.TEST
    assert samples_fingerprint(flipped) == base


def test_large_entry_is_filled_in_batches(tmp_path: Path):
    samples = MockBenchmark(n_samples=20).samples()
    dataset = GappyDataset([0])  # in each batch, the first sample has no embedding
    whole = MockEmbeddingDataset().subset(samples)
    reads: list[int] = []
    original = dataset.subset

    def counting(locations: Locations) -> Pixels:
        reads.append(len(locations))
        return original(locations)

    dataset.subset = counting
    cached = cached_subset(dataset, samples, "mock", tmp_path, spot_check=0, batch=7)
    assert reads == [7, 7, 6]
    expected_missing = np.zeros(20, dtype=np.int64)
    expected_missing[[0, 7, 14]] = 1
    np.testing.assert_array_equal(cached.attrs["missing_pixels"], expected_missing)
    kept = ~np.isin(whole["sample"].values, [0, 7, 14])
    np.testing.assert_array_equal(cached["sample"], whole["sample"][kept])
    np.testing.assert_array_equal(cached.values, whole.values[kept])
    hit = cached_subset(dataset, samples, "mock", tmp_path, spot_check=0, batch=7)
    xr.testing.assert_identical(hit, cached)
    assert reads == [7, 7, 6]


def test_failed_write_leaves_no_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(xr.Dataset, "to_zarr", fail)
    with pytest.raises(OSError, match="disk full"):
        cached_subset(MockEmbeddingDataset(), MockBenchmark().samples(), "mock", tmp_path)
    assert not list((tmp_path / "mock").iterdir())


def test_run_with_cache_matches_run_without(tmp_path: Path):
    dataset = CountingDataset()
    expected = run(dataset, MockBenchmark(), MockHead())
    assert run(dataset, MockBenchmark(), MockHead(), cache_root=tmp_path) == expected
    assert run(dataset, MockBenchmark(), MockHead(), cache_root=tmp_path) == expected
    assert dataset.reads == [200, 200, 10]  # without the cache, to fill it, spot check


def test_run_smoke_test_skips_cache(tmp_path: Path):
    run(MockEmbeddingDataset(), MockBenchmark(), MockHead(), 0.1, cache_root=tmp_path)
    assert not tmp_path.exists() or not list(tmp_path.iterdir())


def test_cache_hit_still_reports_missing_embeddings(tmp_path: Path):
    for _ in range(2):  # fill, then hit
        with pytest.warns(MissingEmbeddingsWarning, match="3 / 200"):
            run(GappyDataset([0, 1, 2]), MockBenchmark(), MockHead(), cache_root=tmp_path)
