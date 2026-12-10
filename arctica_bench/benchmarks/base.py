from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import StrEnum

from arctica_bench.schemas import Metric, SampleLabels, Samples


class Split(StrEnum):
    TRAIN = "train"
    VAL = "val"  # neither trained on nor scored; most benchmarks have none
    TEST = "test"


class Benchmark(ABC):
    """A labelled dataset with fixed splits.

    Each sample is a geometry with a year and a split, and has a label of a subclass-specific
    shape: one value per sample for a `PointBenchmark` or `PolygonBenchmark`, one map per
    sample for a `RasterBenchmark`.
    """

    name: str

    # The metrics to report, by name. The head computes them on its test-split predictions.
    metrics: Mapping[str, Metric]

    # Train samples a head trains on, at most: `run()` draws them at random (with a fixed seed)
    # when a benchmark has more. None trains on all of them.
    max_train_samples: int | None = None

    @abstractmethod
    def samples(self) -> Samples:
        """Return the samples, one row each.

        Columns: `geometry`, `year` and `split` (a `Split` value). The CRS must be set.
        """

    @abstractmethod
    def labels(self) -> SampleLabels:
        """Return the labels, with a leading `sample` dim aligned with the rows of `samples()`.

        The `sample` coord is the positional row index, as in `EmbeddingDataset.subset`.
        """


class PointBenchmark(Benchmark):
    """A benchmark where each sample is a single point with a single label (e.g. TreeSatAI).

    `samples()` geometries are Points, and `labels()` has dims `("sample",)`: the pixel
    under each point is classified into one label.
    """


class PolygonBenchmark(Benchmark):
    """A benchmark where each sample is a polygon with a single label (e.g. a field parcel).

    `samples()` geometries are Polygons, and `labels()` has dims `("sample",)`. Embedding datasets
    return the pixels inside each polygon, and each pixel is classified with the polygon's label.
    Placeholder: no implementations yet.
    """


class RasterBenchmark(Benchmark):
    """A benchmark where each sample is a raster tile with a per-pixel label map.

    Placeholder: no implementations yet. `samples()` geometries are the tile footprints, and
    `labels()` has dims `("sample", "y", "x")` on a grid of `resolution` metres per pixel.
    """

    @property
    @abstractmethod
    def resolution(self) -> float:
        """Label grid resolution, in metres per pixel."""
