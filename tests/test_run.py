import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Self

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from shapely.geometry import Point

from arctica_bench.benchmarks import MockBenchmark, Split
from arctica_bench.benchmarks.base import Metric
from arctica_bench.embeddings import MockEmbeddingDataset
from arctica_bench.heads import KNNHead, MockHead
from arctica_bench.heads.base import Features, Labels
from arctica_bench.run import (
    MissingEmbeddingsWarning,
    _prepare,
    _smoke_test_subsample,
    missing_embeddings_report,
    run,
    run_folds,
)
from arctica_bench.schemas import Locations, Pixels


def test_subset_shape_and_determinism():
    dataset = MockEmbeddingDataset(dim=8)
    samples = MockBenchmark(n_samples=10).samples()
    pixels = dataset.subset(samples)
    assert pixels.dims == ("pixel", "band")
    assert pixels.shape == (10, 8)
    np.testing.assert_array_equal(pixels, dataset.subset(samples))


def test_subset_ignores_input_crs():
    dataset = MockEmbeddingDataset(dim=8)
    samples = MockBenchmark(n_samples=10).samples()
    np.testing.assert_array_equal(
        dataset.subset(samples), dataset.subset(samples.to_crs("EPSG:25832"))
    )


def test_run_returns_metrics():
    metrics = run(MockEmbeddingDataset(), MockBenchmark(), MockHead())
    assert set(metrics) == {"accuracy", "f1_macro"}
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_smoke_test_subsample_keeps_each_split():
    samples = MockBenchmark(n_samples=200).samples()
    labels = MockBenchmark(n_samples=200).labels()
    sub, sub_labels = _smoke_test_subsample(samples, labels, 0.1, seed=42)
    assert len(sub) == len(sub_labels) == 20
    assert set(sub["split"]) == {Split.TRAIN, Split.TEST}
    assert list(sub_labels["sample"].values) == list(range(20))
    # Rows still line up with their labels: the mock embeds by location, so look rows up.
    orig = {
        (g.x, g.y): int(label) for g, label in zip(samples.geometry, labels.values, strict=True)
    }
    assert [orig[(g.x, g.y)] for g in sub.geometry] == list(sub_labels.values)
    sub2, _ = _smoke_test_subsample(samples, labels, 0.1, seed=42)
    assert sub.equals(sub2)


def test_run_smoke_test_fraction():
    metrics = run(MockEmbeddingDataset(), MockBenchmark(), MockHead(), smoke_test_fraction=0.1)
    assert set(metrics) == {"accuracy", "f1_macro"}
    for bad in [0.0, 1.5]:
        with pytest.raises(ValueError, match="smoke_test_fraction"):
            run(MockEmbeddingDataset(), MockBenchmark(), MockHead(), smoke_test_fraction=bad)


class RecordingHead(MockHead):
    def fit(self, train: xr.DataArray) -> Self:
        self.train = train
        return super().fit(train)

    def evaluate(self, test: xr.DataArray, metrics: Mapping[str, Metric]) -> dict[str, float]:
        self.test = test
        return super().evaluate(test, metrics)


def test_run_passes_labelled_splits_to_head():
    bench, head = MockBenchmark(), RecordingHead()
    run(MockEmbeddingDataset(), bench, head)
    split = bench.samples()["split"].to_numpy()
    for pixels, which in [(head.train, Split.TRAIN), (head.test, Split.TEST)]:
        assert pixels.dims == ("pixel", "band")
        assert (pixels["split"] == which).all()
        np.testing.assert_array_equal(pixels["sample"], np.flatnonzero(split == which))
        np.testing.assert_array_equal(pixels["label"], bench.labels()[pixels["sample"]])


class GappyDataset(MockEmbeddingDataset):
    """The mock, but without embeddings for the samples in `gaps`."""

    name = "gappy"

    def __init__(self, gaps: list[int]) -> None:
        super().__init__()
        self.gaps = gaps

    def subset(self, locations: Locations) -> Pixels:
        pixels = super().subset(locations)
        keep = ~np.isin(pixels["sample"].values, self.gaps)
        missing = np.zeros(len(locations), dtype=np.int64)
        missing[self.gaps] = 1
        return pixels.isel(pixel=keep).assign_attrs(missing_pixels=missing)


def test_run_warns_about_missing_embeddings():
    bench = MockBenchmark()
    split, label = bench.samples()["split"].to_numpy(), bench.labels().values
    train, test = np.flatnonzero(split == Split.TRAIN), np.flatnonzero(split == Split.TEST)
    gaps = [int(train[0]), int(train[1]), int(test[0])]
    head = RecordingHead()
    with pytest.warns(MissingEmbeddingsWarning) as record:
        run(GappyDataset(gaps), bench, head)
    (warning,) = record
    message = str(warning.message)
    assert message.startswith(
        "MISSING EMBEDDINGS: gappy has no valid embedding for 3 / 200 (1.50%) pixels"
    )
    assert "affecting 3 / 200 (1.50%) samples (3 of them without any pixel)" in message
    lines = message.splitlines()
    rows = {line.split()[0]: line.split()[1:] for line in lines[2:]}
    assert rows["all"][:4] == ["3", "/", "200", "(1.50%)"]
    n_train, n_test = len(train), len(test)
    assert rows["train"][:4] == ["2", "/", str(n_train), f"({200 / n_train:.2f}%)"]
    assert rows["test"][:4] == ["1", "/", str(n_test), f"({100 / n_test:.2f}%)"]
    # Within each split, one row per class that lost samples, as a fraction of that class.
    test_class = label[test[0]]
    in_class = int(((split == Split.TEST) & (label == test_class)).sum())
    test_rows = lines[lines.index(next(line for line in lines if line.split()[0] == "test")) :]
    assert test_rows[1].split()[:5] == [
        str(test_class),
        "1",
        "/",
        str(in_class),
        f"({100 / in_class:.2f}%)",
    ]
    # The missing samples are left out of training and scoring.
    used = set(head.train["sample"].values) | set(head.test["sample"].values)
    assert not set(gaps) & used
    assert len(used) == 200 - len(gaps)


def test_run_without_missing_embeddings_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingEmbeddingsWarning)
        run(MockEmbeddingDataset(), MockBenchmark(), MockHead())


def test_report_counts_pixels_of_partly_missing_samples():
    samples = gpd.GeoDataFrame(
        {"year": 2020, "split": [Split.TRAIN, Split.TRAIN, Split.TEST]},
        geometry=[Point(0, 0)] * 3,
        crs=4326,
    )
    labels = xr.DataArray([0, 1, 1], dims="sample")
    # Sample 0 got 3 of its 4 pixels, sample 1 all 2, sample 2 none of its 5.
    pixels = xr.DataArray(
        np.zeros((5, 2)),
        dims=("pixel", "band"),
        coords={"sample": ("pixel", [0, 0, 0, 1, 1])},
        attrs={"missing_pixels": np.array([1, 0, 5])},
    )
    report = missing_embeddings_report("ds", pixels, samples, labels, classes=["oak", "beech"])
    assert report is not None
    assert "for 6 / 11 (54.55%) pixels" in report
    assert "affecting 2 / 3 (66.67%) samples (1 of them without any pixel)" in report
    rows = [line.split() for line in report.splitlines()[2:]]
    assert rows == [
        ["all", "2", "/", "3", "(66.67%)", "1", "6", "/", "11", "(54.55%)"],
        ["train", "1", "/", "2", "(50.00%)", "0", "1", "/", "6", "(16.67%)"],
        ["oak", "1", "/", "1", "(100.00%)", "0", "1", "/", "4", "(25.00%)"],
        ["test", "1", "/", "1", "(100.00%)", "1", "5", "/", "5", "(100.00%)"],
        ["beech", "1", "/", "1", "(100.00%)", "1", "5", "/", "5", "(100.00%)"],
    ]


# Validation samples, the train cap and cross-validation folds.
class FoldedBenchmark(MockBenchmark):
    """The mock, with every `k`-th sample (from `offset`) in the test split and the next one in
    the validation split, like one fold of a cross-validation, and an optional train cap."""

    def __init__(self, offset: int = 0, k: int = 4, max_train: int | None = None) -> None:
        super().__init__(n_samples=40)
        split = np.full(40, Split.TRAIN, dtype=object)
        split[offset::k] = Split.TEST
        split[(offset + 1) % k :: k] = Split.VAL
        self._samples = self._samples.assign(split=split)
        self.max_train_samples = max_train


class CountingDataset(MockEmbeddingDataset):
    """The mock, recording how many locations each `subset` call reads."""

    def __init__(self) -> None:
        super().__init__(dim=8)
        self.reads: list[int] = []

    def subset(self, locations: Locations) -> Pixels:
        self.reads.append(len(locations))
        return super().subset(locations)


class Recording(MockHead):
    """The mock head, recording the labels it trains on."""

    seen: list[np.ndarray]

    def _fit(self, x: Features, y: Labels) -> None:
        self.seen = getattr(self, "seen", []) + [y]
        super()._fit(x, y)


def test_validation_samples_are_neither_read_nor_trained_on_nor_scored():
    dataset, head = CountingDataset(), Recording()
    train, test = _prepare(dataset, FoldedBenchmark())
    assert dataset.reads == [30]  # 10 test, 20 train; the 10 validation samples aren't read
    assert (train.sizes["pixel"], test.sizes["pixel"]) == (20, 10)
    run(dataset, FoldedBenchmark(), head)
    assert len(head.seen[0]) == 20


def test_train_is_capped_at_max_train_samples_with_a_fixed_draw():
    train, test = _prepare(CountingDataset(), FoldedBenchmark(max_train=5))
    assert (train.sizes["pixel"], test.sizes["pixel"]) == (5, 10)
    again, _ = _prepare(CountingDataset(), FoldedBenchmark(max_train=5))
    xr.testing.assert_identical(train, again)


def test_the_cache_holds_every_sample_and_runs_match_without_it(tmp_path: Path):
    dataset = CountingDataset()
    benchmark = FoldedBenchmark(max_train=5)
    expected = _prepare(dataset, benchmark)
    dataset.reads.clear()
    cached = _prepare(dataset, benchmark, cache_root=tmp_path)
    assert dataset.reads == [40]  # all samples: other folds use the ones this one leaves out
    for a, b in zip(expected, cached, strict=True):
        np.testing.assert_array_equal(a.values, b.values)
        np.testing.assert_array_equal(a["sample"], b["sample"])
        np.testing.assert_array_equal(a["label"], b["label"])


def test_folds_share_one_cache_entry(tmp_path: Path):
    dataset = CountingDataset()
    for offset in range(4):
        run(dataset, FoldedBenchmark(offset), MockHead(), cache_root=tmp_path)
    assert dataset.reads == [40, 10, 10, 10]  # one fill, then spot checks


def test_missing_embeddings_are_reported_for_the_samples_used(tmp_path: Path):
    gappy = GappyDataset([0, 1])  # sample 0 is a test sample, sample 1 a validation one
    for cache_root in (None, tmp_path):
        with pytest.warns(MissingEmbeddingsWarning) as caught:
            run(gappy, FoldedBenchmark(), MockHead(), cache_root=cache_root)
        if cache_root is None:
            continue  # without the cache, `gaps` index the samples read, not the benchmark's
        assert "affecting 1 / 30 (3.33%) samples" in str(caught[0].message)


def test_smoke_test_reads_a_fraction_of_the_samples_used():
    dataset = CountingDataset()
    run(dataset, FoldedBenchmark(), MockHead(), smoke_test_fraction=0.1)
    assert dataset.reads == [3]  # train 20 -> 2, test 10 -> 1; validation samples aren't read


def test_run_folds_pools_the_test_predictions():
    folds = [FoldedBenchmark(offset) for offset in range(4)]
    dataset = MockEmbeddingDataset()
    pooled = run_folds(dataset, folds, KNNHead)
    y_true, y_pred = [], []
    for benchmark in folds:
        train, test = _prepare(dataset, benchmark)
        y_true.append(test["label"].values)
        y_pred.append(KNNHead().fit(train).predict(test).values)
    t, p = np.concatenate(y_true), np.concatenate(y_pred)
    assert len(t) == 40  # every sample is a test sample in one fold
    assert pooled == {name: float(m(t, p)) for name, m in folds[0].metrics.items()}
