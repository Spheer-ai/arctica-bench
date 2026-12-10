import os
import warnings

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import zarr
from shapely.geometry import Point

from arctica_bench.embeddings import OlmoEarth64EmbeddingDataset, OlmoEarthEmbeddingDataset

YEARS = [2017, 2018]
DIM, SIZE, RES = 128, 32, 10.0
NODATA = -128
QUANTIZATION = {"method": "signed_power", "power": 2.0, "nodata": NODATA}
# Zone -> (EPSG code, a lon/lat inside the zone the grid is centred on).
ZONES = {"utm31": (32631, (4.9, 52.4)), "utm32": (32632, (9.9, 52.5))}


def origin(zone: str) -> tuple[float, float]:
    """Top-left corner of the zone's grid, which has the zone's anchor point in its middle."""
    epsg, (lon, lat) = ZONES[zone]
    x, y = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    return RES * (x // RES) - RES * SIZE / 2, RES * (y // RES) + RES * SIZE / 2


def raw(zone: int) -> np.ndarray:
    t, b, r, c = np.indices((len(YEARS), DIM, SIZE, SIZE))
    q = ((r * 7 + c * 3 + b * 11 + t * 5 + zone) % 255 - 127).astype(np.int8)
    q[0, :, 10, 10] = NODATA  # no embedding
    q[0, 100, 12, 12] = NODATA  # a missing band beyond the 64-d prefix
    return q


def expected(zone: str, year: int, row: int, col: int) -> np.ndarray:
    q = raw(int(zone[3:]))[YEARS.index(year), :, row, col].astype(np.float32) / 127.5
    return np.sign(q) * q**2


def in_4326(zone: str, row: int, col: int) -> Point:
    x0, y0 = origin(zone)
    x, y = x0 + RES * (col + 0.5), y0 - RES * (row + 0.5)
    epsg = ZONES[zone][0]
    return Point(*pyproj.Transformer.from_crs(epsg, 4326, always_xy=True).transform(x, y))


def locations(points: list[Point], years: list[int]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"year": years}, geometry=points, crs=4326)


@pytest.fixture(scope="module")
def store_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A small store laid out like the release: a group per UTM zone, int8, 128 bands."""
    path = str(tmp_path_factory.mktemp("olmoearth") / "embeddings.zarr")
    attrs = {
        "geoemb:dimensions": DIM,
        "geoemb:matryoshka_dims": [128, 64],
        "geoemb:quantization": QUANTIZATION,
    }
    root = zarr.open_group(path, mode="w", attributes=attrs)
    for zone, (epsg, _) in ZONES.items():
        x0, y0 = origin(zone)
        group = root.create_group(
            zone,
            attributes={
                **attrs,
                "proj:code": f"EPSG:{epsg}",
                "spatial:dimensions": ["y", "x"],
                "spatial:transform": [RES, 0.0, x0, 0.0, -RES, y0],
                "spatial:shape": [SIZE, SIZE],
            },
        )
        group.create_array(
            "embeddings",
            data=raw(int(zone[3:])),
            chunks=(1, 64, 8, 8),
            shards=(1, DIM, 16, 16),
            fill_value=NODATA,
            dimension_names=["time", "band", "y", "x"],
        )
        group.create_array("time", data=np.array(YEARS, dtype="int32"), dimension_names=["time"])
    # Consolidated metadata is not in the Zarr v3 spec (zarr warns), but the real store has it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zarr.consolidate_metadata(path)
    return path


def test_metadata(store_path: str):
    full, half = OlmoEarthEmbeddingDataset(store_path), OlmoEarth64EmbeddingDataset(store_path)
    assert full.years == half.years == YEARS
    assert (full.dim, half.dim) == (128, 64)
    assert (full.name, half.name) == ("olmoearth_v1_3", "olmoearth_v1_3_64d")


def test_dequantizes_across_zones(store_path: str):
    cells = [("utm32", 3, 4), ("utm31", 20, 25), ("utm32", 30, 7)]
    years = [2018, 2017, 2017]
    out = OlmoEarthEmbeddingDataset(store_path).subset(
        locations([in_4326(*c) for c in cells], years)
    )
    assert out.shape == (3, DIM)
    assert out.dtype == np.float32
    assert list(out["sample"]) == [0, 1, 2]
    assert list(out["crs"]) == ["EPSG:32632", "EPSG:32631", "EPSG:32632"]
    assert out.attrs["dataset"] == "olmoearth_v1_3"
    for i, (cell, year) in enumerate(zip(cells, years, strict=True)):
        np.testing.assert_allclose(out[i], expected(cell[0], year, *cell[1:]), rtol=1e-6)


def test_64d_is_the_leading_bands(store_path: str):
    points = [in_4326("utm31", 5, 6), in_4326("utm32", 12, 12)]
    locs = locations(points, [2017, 2017])
    full = OlmoEarthEmbeddingDataset(store_path).subset(locs)
    half = OlmoEarth64EmbeddingDataset(store_path).subset(locs)
    assert half.sizes["band"] == 64
    assert half.attrs["dataset"] == "olmoearth_v1_3_64d"
    # (12, 12) misses band 100 only: invalid at 128-d, valid at 64-d.
    assert list(full.attrs["missing_pixels"]) == [0, 1]
    assert list(half.attrs["missing_pixels"]) == [0, 0]
    np.testing.assert_array_equal(half.values[0], full.values[0, :64])
    np.testing.assert_allclose(half[1], expected("utm32", 2017, 12, 12)[:64], rtol=1e-6)


def test_nodata_and_unknown_zones_are_missing(store_path: str):
    points = [
        in_4326("utm31", 10, 10),  # nodata in 2017 ...
        in_4326("utm31", 10, 10),  # ... but not in 2018
        Point(20.0, 50.0),  # zone utm34, not in the store
    ]
    out = OlmoEarthEmbeddingDataset(store_path).subset(locations(points, [2017, 2018, 2017]))
    assert list(out.attrs["missing_pixels"]) == [1, 0, 1]
    assert list(out["sample"]) == [1]


@pytest.mark.skipif(not os.environ.get("ARCTICA_NETWORK_TESTS"), reason="needs network")
def test_olmoearth_live():
    dataset = OlmoEarthEmbeddingDataset()
    assert dataset.dim == 128
    assert dataset.years == list(range(2017, 2026))
    # Lower Saxony (TreeSatAI area) and the Netherlands, two zones.
    points = [Point(9.9 + 0.05 * i, 52.5) for i in range(4)] + [Point(5.3, 52.1)]
    out = dataset.subset(locations(points * 2, [2017] * 5 + [2020] * 5))
    assert list(out["sample"]) == list(range(10))
    assert set(out["crs"].values) == {"EPSG:32631", "EPSG:32632"}
    assert np.isfinite(out.values).all()
    half = OlmoEarth64EmbeddingDataset().subset(locations(points, [2017] * 5))
    np.testing.assert_array_equal(half.values, out.values[:5, :64])
