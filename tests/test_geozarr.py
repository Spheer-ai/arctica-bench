import os
from collections import defaultdict
from collections.abc import AsyncIterator, Iterable, Sequence
from typing import Any

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import zarr
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry
from zarr.abc.buffer import Buffer
from zarr.abc.store import ByteRequest, SuffixByteRequest
from zarr.core.buffer import BufferPrototype
from zarr.storage import LocalStore, WrapperStore

from arctica_bench.embeddings import AlphaEarthEmbeddingDataset, GeoZarrEmbeddingDataset
from arctica_bench.embeddings.geozarr import s3_storage_options

RES, X0, Y0 = 0.001, 10.0, 50.0
YEARS = [2020, 2021]
SHAPE = (len(YEARS), 4, 512, 512)  # (time, band, y, x)
NODATA = -128


def raw_values() -> np.ndarray:
    t, b, r, c = np.indices(SHAPE)
    q = ((r * 7 + c * 3 + b * 11 + t * 5) % 255 - 127).astype(np.int8)
    q[0, :, 300:310, 300:310] = NODATA  # fully missing block
    q[0, 2, 400, 400] = NODATA  # one missing band
    return q


def decode(q: np.ndarray) -> np.ndarray:
    q = q.astype(np.float32) / 127.5
    return np.sign(q) * q**2


def centre(row: int, col: int) -> tuple[float, float]:
    return X0 + RES * (col + 0.5), Y0 - RES * (row + 0.5)


def locations(
    geoms: Iterable[BaseGeometry], years: Sequence[int], crs: str = "EPSG:4326"
) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"year": years}, geometry=list(geoms), crs=crs)


@pytest.fixture(scope="module")
def store_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = str(tmp_path_factory.mktemp("geozarr") / "store.zarr")
    group = zarr.open_group(
        path,
        mode="w",
        attributes={
            "proj:code": "EPSG:4326",
            "spatial:dimensions": ["y", "x"],
            "spatial:transform": [RES, 0.0, X0, 0.0, -RES, Y0],
            "spatial:shape": list(SHAPE[2:]),
            "geoemb:dimensions": SHAPE[1],
            "geoemb:quantization": {"method": "signed_square", "nodata": NODATA},
        },
    )
    arr = group.create_array(
        "embeddings",
        shape=SHAPE,
        dtype="int8",
        chunks=(1, 4, 64, 64),
        shards=(1, 4, 256, 256),
        fill_value=NODATA,
        dimension_names=["time", "band", "y", "x"],
    )
    arr[:] = raw_values()
    group.create_array("time", data=np.array(YEARS, dtype="int32"), dimension_names=["time"])
    group.create_array("band", data=np.array(["A0", "A1", "A2", "A3"]), dimension_names=["band"])
    return path


@pytest.fixture(scope="module")
def dataset(store_path: str) -> GeoZarrEmbeddingDataset:
    return GeoZarrEmbeddingDataset(store_path)


def test_metadata(dataset: GeoZarrEmbeddingDataset):
    assert dataset.years == YEARS
    assert dataset.dim == 4
    assert dataset.crs == pyproj.CRS("EPSG:4326")
    assert dataset.bounds == pytest.approx((X0, Y0 - 512 * RES, X0 + 512 * RES, Y0))
    assert list(dataset.data["band"].values) == ["A0", "A1", "A2", "A3"]


def test_points_select_exact_pixel(dataset: GeoZarrEmbeddingDataset):
    out = dataset.subset(locations([Point(centre(10, 20)), Point(centre(130, 5))], [2021, 2020]))
    assert out.dims == ("pixel", "band")
    assert out.dtype == np.float32
    assert list(out["sample"]) == [0, 1]
    assert list(out["year"]) == [2021, 2020]
    np.testing.assert_allclose(out[0], decode(raw_values()[1, :, 10, 20]))
    np.testing.assert_allclose(out[1], decode(raw_values()[0, :, 130, 5]))
    assert (float(out["x"][0]), float(out["y"][0])) == pytest.approx(centre(10, 20))


def test_polygon_selects_inner_pixels(dataset: GeoZarrEmbeddingDataset):
    # Exactly covers rows 100..103 and cols 200..204.
    poly = box(X0 + 200 * RES, Y0 - 104 * RES, X0 + 205 * RES, Y0 - 100 * RES)
    out = dataset.subset(locations([poly], [2020]))
    assert out.sizes["pixel"] == 20
    expected = decode(raw_values()[0, :, 100:104, 200:205]).reshape(4, -1).T
    np.testing.assert_allclose(out.values, expected)
    assert (out["sample"] == 0).all()


def test_polygon_across_chunk_and_shard_borders(dataset: GeoZarrEmbeddingDataset):
    # Rows 250..261, cols 60..69: crosses inner-chunk and shard boundaries.
    poly = box(X0 + 60 * RES, Y0 - 262 * RES, X0 + 70 * RES, Y0 - 250 * RES)
    out = dataset.subset(locations([poly], [2021]))
    assert out.sizes["pixel"] == 12 * 10
    expected = decode(raw_values()[1, :, 250:262, 60:70]).reshape(4, -1).T
    np.testing.assert_allclose(np.sort(out.values, axis=0), np.sort(expected, axis=0))


def test_tiny_polygon_falls_back_to_centroid_pixel(dataset: GeoZarrEmbeddingDataset):
    x, y = centre(42, 42)
    out = dataset.subset(locations([box(x - RES / 10, y - RES / 10, x, y)], [2020]))
    assert out.sizes["pixel"] == 1
    np.testing.assert_allclose(out[0], decode(raw_values()[0, :, 42, 42]))


def test_missing_pixels_are_dropped_and_counted(dataset: GeoZarrEmbeddingDataset):
    geoms: list[BaseGeometry] = [
        Point(centre(1, 1)),
        Point(centre(305, 305)),  # nodata in every band
        Point(centre(400, 400)),  # nodata in one band
        Point(0.0, 0.0),  # outside the grid
        box(X0 + 298 * RES, Y0 - 302 * RES, X0 + 302 * RES, Y0 - 298 * RES),  # 4x4, 2x2 nodata
        box(X0 - 2 * RES, Y0 - 2 * RES, X0 + 2 * RES, Y0),  # 2x4, half beyond the grid
        Point(),  # empty: covers no pixel
    ]
    out = dataset.subset(locations(geoms, [2020] * 7))
    assert list(out.attrs["missing_pixels"]) == [0, 1, 1, 1, 4, 4, 0]
    counts = np.bincount(out["sample"].values, minlength=7)
    assert list(counts) == [1, 0, 0, 0, 12, 4, 0]
    assert np.isfinite(out.values).all()


def test_polygon_covering_whole_grid_is_inside(dataset: GeoZarrEmbeddingDataset):
    # Bounds exactly on the grid's edges; year 2021 has no nodata.
    poly = box(X0, Y0 - 512 * RES, X0 + 512 * RES, Y0)
    out = dataset.subset(locations([poly], [2021]))
    assert out.sizes["pixel"] == 512 * 512


def test_reprojects_locations(dataset: GeoZarrEmbeddingDataset):
    x, y = pyproj.Transformer.from_crs(4326, 25832, always_xy=True).transform(*centre(77, 88))
    out = dataset.subset(locations([Point(x, y)], [2021], crs="EPSG:25832"))
    np.testing.assert_allclose(out[0], decode(raw_values()[1, :, 77, 88]))


def test_unavailable_year_raises(dataset: GeoZarrEmbeddingDataset):
    with pytest.raises(ValueError, match="not available"):
        dataset.subset(locations([Point(centre(0, 0))], [2019]))


def test_no_locations_give_empty_result(dataset: GeoZarrEmbeddingDataset):
    out = dataset.subset(locations([], []))
    assert out.shape == (0, 4)


@pytest.fixture(scope="module")
def float_store_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """An unsharded, unquantized float32 store with NaN as nodata."""
    path = str(tmp_path_factory.mktemp("geozarr") / "float.zarr")
    group = zarr.open_group(
        path,
        mode="w",
        attributes={
            "proj:code": "EPSG:4326",
            "spatial:dimensions": ["y", "x"],
            "spatial:transform": [RES, 0.0, X0, 0.0, -RES, Y0],
        },
    )
    values = decode(raw_values())
    values[0, :, 300:310, 300:310] = np.nan  # fully missing block
    values[0, 2, 400, 400] = np.nan  # one missing band
    arr = group.create_array(
        "embeddings",
        shape=SHAPE,
        dtype="float32",
        chunks=(1, 4, 64, 64),
        fill_value=np.nan,
        dimension_names=["time", "band", "y", "x"],
    )
    arr[:] = values
    group.create_array("time", data=np.array(YEARS, dtype="int32"), dimension_names=["time"])
    return path


def test_unsharded_float_store(float_store_path: str):
    dataset = GeoZarrEmbeddingDataset(float_store_path)
    geoms: list[BaseGeometry] = [
        Point(centre(10, 20)),
        box(X0 + 60 * RES, Y0 - 70 * RES, X0 + 70 * RES, Y0 - 60 * RES),  # crosses 4 chunks
    ]
    out = dataset.subset(locations(geoms, [2020] * 2))
    np.testing.assert_allclose(out[0], decode(raw_values()[0, :, 10, 20]))
    assert (out["sample"] == 1).sum() == 100

    nan = [Point(centre(305, 305)), Point(centre(400, 400))]  # NaN in every band / in one band
    out = dataset.subset(locations(geoms + nan, [2020] * 4))
    assert list(out.attrs["missing_pixels"]) == [0, 0, 1, 1]
    assert set(out["sample"].values) == {0, 1}
    assert np.isfinite(out.values).all()


class CountingStore(WrapperStore[LocalStore]):
    """Records every byte range requested per key, whichever read path zarr takes."""

    def __init__(self, store: LocalStore) -> None:
        super().__init__(store)
        self.requests: defaultdict[str, list[ByteRequest | None]] = defaultdict(list)

    async def get(
        self, key: str, prototype: BufferPrototype, byte_range: ByteRequest | None = None
    ) -> Buffer | None:
        self.requests[key].append(byte_range)
        return await super().get(key, prototype, byte_range)

    def get_sync(
        self,
        key: str,
        *,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        self.requests[key].append(byte_range)
        return super().get_sync(key, prototype=prototype, byte_range=byte_range)

    async def get_ranges(
        self, key: str, byte_ranges: Sequence[ByteRequest | None], **kwargs: Any
    ) -> AsyncIterator[Sequence[tuple[int, Buffer | None]]]:
        self.requests[key].extend(byte_ranges)
        async for group in super().get_ranges(key, byte_ranges, **kwargs):
            yield group


def test_reads_only_intersecting_chunks(store_path: str):
    store = CountingStore(LocalStore(store_path, read_only=True))
    dataset = GeoZarrEmbeddingDataset(store)
    store.requests.clear()

    # Two points in the same inner chunk of shard (0, 0), one in shard (1, 1), year 2021.
    geoms = [Point(centre(3, 3)), Point(centre(10, 12)), Point(centre(300, 300))]
    dataset.subset(locations(geoms, [2021] * 3))

    chunks = {k: r for k, r in store.requests.items() if k.startswith("embeddings/c/")}
    assert set(chunks) == {"embeddings/c/1/0/0/0", "embeddings/c/1/0/1/1"}
    # Per shard: the shard index plus a single byte range for the one inner chunk needed, so
    # the two points sharing a chunk are read once.
    for ranges in chunks.values():
        assert len(ranges) == 2
        assert all(r is not None for r in ranges)


def test_reads_each_shard_index_once(store_path: str):
    store = CountingStore(LocalStore(store_path, read_only=True))
    dataset = GeoZarrEmbeddingDataset(store)
    store.requests.clear()

    # Points in four different inner chunks of shard (0, 0), and a polygon spanning two more.
    geoms: list[BaseGeometry] = [
        Point(centre(r, c)) for r, c in [(1, 1), (70, 1), (1, 70), (130, 200)]
    ]
    geoms.append(box(X0 + 60 * RES, Y0 - 20 * RES, X0 + 70 * RES, Y0 - 10 * RES))
    dataset.subset(locations(geoms, [2020] * len(geoms)))

    (ranges,) = [r for k, r in store.requests.items() if k.startswith("embeddings/c/")]
    assert sum(isinstance(r, SuffixByteRequest) for r in ranges) == 1


@pytest.mark.skipif(not os.environ.get("ARCTICA_NETWORK_TESTS"), reason="needs network")
def test_aef_mosaic_live():
    dataset = AlphaEarthEmbeddingDataset()
    assert dataset.name == "alphaearth"
    assert dataset.dim == 64
    assert 2020 in dataset.years
    geoms: list[BaseGeometry] = [Point(10.0 + 0.01 * i, 52.0) for i in range(5)]
    geoms.append(box(9.0, 51.0, 9.0005, 51.0003))
    locs = locations(geoms, [2020] * 6)
    out = dataset.subset(locs)
    assert out.sizes["band"] == 64
    assert set(out["sample"].values) == set(range(len(locs)))
    assert np.isfinite(out.values).all()
    np.testing.assert_allclose(np.linalg.norm(out.values, axis=1), 1.0, atol=0.05)


def test_s3_storage_options_size_the_connection_pool():
    # botocore's default pool of 10 would cap the reads in flight below `max_workers`.
    assert s3_storage_options("s3://bucket/store", None, 64) == {
        "anon": True,
        "config_kwargs": {"max_pool_connections": 64},
    }
    given = {"key": "k", "config_kwargs": {"max_pool_connections": 8, "retries": {}}}
    assert s3_storage_options("s3://bucket/store", given, 64) == given
    assert s3_storage_options("/local/store", None, 64) is None


def test_signed_power_quantization(store_path: str):
    quantization = {"method": "signed_power", "power": 3.0, "nodata": NODATA}
    dataset = GeoZarrEmbeddingDataset(store_path, quantization=quantization)
    out = dataset.subset(locations([Point(centre(5, 6))], [2021]))
    q = raw_values()[1, :, 5, 6].astype(np.float32) / 127.5
    np.testing.assert_allclose(out[0], np.sign(q) * np.abs(q) ** 3, rtol=1e-6)


def test_signed_power_of_two_is_signed_square(store_path: str, dataset: GeoZarrEmbeddingDataset):
    quantization = {"method": "signed_power", "power": 2.0, "nodata": NODATA}
    power = GeoZarrEmbeddingDataset(store_path, quantization=quantization)
    locs = locations([Point(centre(5, 6)), Point(centre(305, 305))], [2020, 2020])
    a, b = power.subset(locs), dataset.subset(locs)
    np.testing.assert_array_equal(a.values, b.values)
    assert list(a.attrs["missing_pixels"]) == list(b.attrs["missing_pixels"]) == [0, 1]


def test_dim_keeps_leading_bands(store_path: str, dataset: GeoZarrEmbeddingDataset):
    leading = GeoZarrEmbeddingDataset(store_path, dim=2)
    assert leading.dim == 2
    locs = locations([Point(centre(5, 6)), Point(centre(400, 400))], [2020, 2020])
    out, full = leading.subset(locs), dataset.subset(locs)
    assert list(out["band"].values) == ["A0", "A1"]
    np.testing.assert_array_equal(out.values[:1], full.values[:, :2])
    # Validity is judged on the kept bands only: (400, 400) lacks band 2, which is dropped.
    assert list(out.attrs["missing_pixels"]) == [0, 0]
    assert list(full.attrs["missing_pixels"]) == [0, 1]


@pytest.mark.parametrize("dim", [0, 5])
def test_dim_out_of_range_raises(store_path: str, dim: int):
    with pytest.raises(ValueError, match="dim must be"):
        GeoZarrEmbeddingDataset(store_path, dim=dim)
