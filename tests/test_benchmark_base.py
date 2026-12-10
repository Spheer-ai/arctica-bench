import geopandas as gpd
import numpy as np
import pytest
import xarray as xr

from arctica_bench.benchmarks import (
    Benchmark,
    MockBenchmark,
    PointBenchmark,
    PolygonBenchmark,
    RasterBenchmark,
    TreeSatAIL1,
    TreeSatAIL2,
    TreeSatAIL3,
)
from arctica_bench.embeddings import MockEmbeddingDataset
from arctica_bench.heads import MockHead
from arctica_bench.run import run


class BufferedMockBenchmark(PolygonBenchmark):
    """MockBenchmark with each point grown into a ~100 m square."""

    name = "mock_polygons"
    metrics = MockBenchmark.metrics

    def __init__(self) -> None:
        self._points = MockBenchmark()

    def samples(self) -> gpd.GeoDataFrame:
        samples = self._points.samples().to_crs("EPSG:25832")
        return samples.set_geometry(samples.buffer(50, cap_style="square"))

    def labels(self) -> xr.DataArray:
        return self._points.labels()


@pytest.mark.parametrize("cls", [MockBenchmark, TreeSatAIL1, TreeSatAIL2, TreeSatAIL3])
def test_point_benchmarks(cls: type[Benchmark]):
    assert issubclass(cls, PointBenchmark)
    assert issubclass(cls, Benchmark)
    assert not issubclass(cls, PolygonBenchmark | RasterBenchmark)


def test_mock_labels_follow_samples():
    bench = MockBenchmark(n_samples=10)
    labels = bench.labels()
    assert labels.dims == ("sample",)
    np.testing.assert_array_equal(labels["sample"], np.arange(len(bench.samples())))


def test_polygon_benchmark_runs_end_to_end():
    bench = BufferedMockBenchmark()
    assert (bench.samples().geom_type == "Polygon").all()
    metrics = run(MockEmbeddingDataset(), bench, MockHead())
    assert set(metrics) == {"accuracy", "f1_macro"}


def test_raster_benchmark_requires_resolution():
    assert issubclass(RasterBenchmark, Benchmark)
    assert "resolution" in RasterBenchmark.__abstractmethods__
    with pytest.raises(TypeError):
        RasterBenchmark()
