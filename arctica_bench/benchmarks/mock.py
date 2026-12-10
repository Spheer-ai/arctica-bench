from collections.abc import Mapping
from functools import partial

import geopandas as gpd
import numpy as np
import xarray as xr
from shapely.geometry import Point
from sklearn.metrics import accuracy_score, f1_score

from arctica_bench.benchmarks.base import PointBenchmark, Split
from arctica_bench.schemas import Metric, SampleLabels, Samples


class MockBenchmark(PointBenchmark):
    """Random points in Germany with random class labels."""

    name = "mock"
    metrics: Mapping[str, Metric] = {
        "accuracy": accuracy_score,
        "f1_macro": partial(f1_score, average="macro"),
    }

    def __init__(self, n_samples: int = 200, n_classes: int = 3, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        xs = rng.uniform(6.0, 15.0, n_samples)
        ys = rng.uniform(47.5, 55.0, n_samples)
        splits = rng.choice([Split.TRAIN, Split.TEST], size=n_samples, p=[0.8, 0.2])
        self._samples = gpd.GeoDataFrame(
            {"year": 2020, "split": splits},
            geometry=[Point(x, y) for x, y in zip(xs, ys, strict=True)],
            crs="EPSG:4326",
        )
        self._labels = xr.DataArray(
            rng.integers(0, n_classes, n_samples),
            dims="sample",
            coords={"sample": np.arange(n_samples)},
            name="label",
        )

    def samples(self) -> Samples:
        return self._samples

    def labels(self) -> SampleLabels:
        return self._labels
