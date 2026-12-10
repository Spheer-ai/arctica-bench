import os
import warnings
from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import zarr
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry

from arctica_bench.embeddings import TesseraEmbeddingDataset

YEARS = [2017, 2018]
DIM, SIZE, RES = 4, 128, 10.0
# Zone -> (EPSG code, a lon/lat inside the zone the grid is centred on).
ZONES = {"utm31": (32631, (4.9, 52.4)), "utm32": (32632, (9.9, 52.5))}


def origin(zone: str) -> tuple[float, float]:
    """Top-left corner of the zone's grid, which has the zone's anchor point in its middle."""
    epsg, (lon, lat) = ZONES[zone]
    x, y = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    return RES * (x // RES) - RES * SIZE / 2, RES * (y // RES) + RES * SIZE / 2


def raw(zone: int) -> tuple[np.ndarray, np.ndarray]:
    t, b, r, c = np.indices((len(YEARS), DIM, SIZE, SIZE))
    emb = ((r * 7 + c * 3 + b * 11 + t * 5 + zone) % 255 - 127).astype(np.int8)
    scales = (0.01 * (1 + t[:, 0] + (r[:, 0] + c[:, 0]) % 5) * (1 + zone)).astype(np.float32)
    scales[0, 10, 10] = np.inf  # no embedding (v1.0 marks it with +inf) ...
    scales[0, 11, 11] = np.nan  # ... v1.1 with NaN
    return emb, scales


def expected(zone: str, year: int, row: int, col: int) -> np.ndarray:
    emb, scales = raw(int(zone[3:]))
    t = YEARS.index(year)
    return emb[t, :, row, col].astype(np.float32) * scales[t, row, col]


def centre(zone: str, row: int, col: int, crs: int | None = None) -> Point:
    x0, y0 = origin(zone)
    x, y = x0 + RES * (col + 0.5), y0 - RES * (row + 0.5)
    if crs is not None:
        x, y = pyproj.Transformer.from_crs(ZONES[zone][0], crs, always_xy=True).transform(x, y)
    return Point(x, y)


def locations(geoms: Sequence[BaseGeometry], years: list[int], crs: int) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"year": years}, geometry=geoms, crs=crs)


def in_4326(zone: str, row: int, col: int) -> Point:
    return centre(zone, row, col, crs=4326)


@pytest.fixture(scope="module")
def store_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = str(tmp_path_factory.mktemp("tessera") / "v1")
    root = zarr.open_group(
        path,
        mode="w",
        attributes={
            "geoemb:dimensions": DIM,
            "geoemb:quantization": {
                "method": "per_pixel_scale",
                "scale": {"type": "array", "array_name": "scales", "nodata": "+inf"},
            },
        },
    )
    for zone, (epsg, _) in ZONES.items():
        x0, y0 = origin(zone)
        group = root.create_group(
            zone,
            attributes={
                "proj:code": f"EPSG:{epsg}",
                "spatial:dimensions": ["y", "x"],
                "spatial:transform": [RES, 0.0, x0, 0.0, -RES, y0],
                "spatial:shape": [SIZE, SIZE],
            },
        )
        emb, scales = raw(int(zone[3:]))
        group.create_array(
            "embeddings",
            data=emb,
            chunks=(1, DIM, 16, 16),
            shards=(1, DIM, 64, 64),
            fill_value=0,
            dimension_names=["time", "band", "y", "x"],
        )
        group.create_array(
            "scales",
            data=scales,
            chunks=(1, 16, 16),
            shards=(1, 64, 64),
            fill_value=np.inf,
            dimension_names=["time", "y", "x"],
        )
        group.create_array("time", data=np.array(YEARS, dtype="int32"), dimension_names=["time"])
        group.create_array("band", data=np.arange(DIM, dtype="int32"), dimension_names=["band"])
    # Consolidated metadata is not in the Zarr v3 spec (zarr warns), but the real store has it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zarr.consolidate_metadata(path)
    return path


@pytest.fixture(scope="module")
def dataset(store_path: str) -> TesseraEmbeddingDataset:
    return TesseraEmbeddingDataset(store_path)


def test_metadata(dataset: TesseraEmbeddingDataset):
    assert dataset.years == YEARS
    assert dataset.dim == DIM
    assert dataset.name == "tessera_v1"


def test_points_across_zones_keep_sample_order(dataset: TesseraEmbeddingDataset):
    cells = [("utm32", 3, 4), ("utm31", 50, 60), ("utm32", 100, 7)]
    years = [2018, 2017, 2017]
    out = dataset.subset(locations([in_4326(*c) for c in cells], years, crs=4326))
    assert out.dims == ("pixel", "band")
    assert out.dtype == np.float32
    assert list(out["sample"]) == [0, 1, 2]
    assert list(out["year"]) == years
    assert list(out["crs"]) == ["EPSG:32632", "EPSG:32631", "EPSG:32632"]
    assert out.attrs["dataset"] == "tessera_v1"
    for i, (cell, year) in enumerate(zip(cells, years, strict=True)):
        np.testing.assert_allclose(out[i], expected(*cell[:1], year, *cell[1:]), rtol=1e-6)
        point = centre(*cell)
        assert (float(out["x"][i]), float(out["y"][i])) == pytest.approx((point.x, point.y))


def test_missing_pixels_counted_at_positions_in_locations(dataset: TesseraEmbeddingDataset):
    geoms = [
        in_4326("utm32", 5, 5),
        in_4326("utm31", 10, 10),  # +inf scale
        in_4326("utm31", 11, 11),  # NaN scale
        in_4326("utm31", 12, 12),
        Point(20.0, 50.0),  # zone utm34, not in the store
        Point(4.9, -60.0),  # zone utm31, outside its grid
    ]
    out = dataset.subset(locations(geoms, [2017] * 6, crs=4326))
    assert list(out.attrs["missing_pixels"]) == [0, 1, 1, 0, 1, 1]
    assert list(out["sample"]) == [0, 3]
    assert np.isfinite(out.values).all()


def test_reprojects_locations(dataset: TesseraEmbeddingDataset):
    cells = [("utm31", 20, 30), ("utm32", 40, 50)]
    out = dataset.subset(locations([centre(*c, crs=25832) for c in cells], [2018] * 2, 25832))
    np.testing.assert_allclose(out[0], expected("utm31", 2018, 20, 30), rtol=1e-6)
    np.testing.assert_allclose(out[1], expected("utm32", 2018, 40, 50), rtol=1e-6)


def test_polygon_across_shards(dataset: TesseraEmbeddingDataset):
    # Rows 60..67, cols 62..65 of utm32: crosses a shard border in both directions.
    x0, y0 = origin("utm32")
    poly = box(x0 + 62 * RES, y0 - 68 * RES, x0 + 66 * RES, y0 - 60 * RES)
    out = dataset.subset(locations([poly], [2017], crs=32632))
    assert out.sizes["pixel"] == 8 * 4
    want = np.stack([expected("utm32", 2017, r, c) for r in range(60, 68) for c in range(62, 66)])
    np.testing.assert_allclose(out.values, want, rtol=1e-6)


def test_no_locations_give_empty_result(dataset: TesseraEmbeddingDataset):
    out = dataset.subset(locations([], [], 4326))
    assert out.shape == (0, DIM)
    assert out.attrs["dataset"] == "tessera_v1"


def test_unavailable_year_raises(dataset: TesseraEmbeddingDataset):
    with pytest.raises(ValueError, match="not available"):
        dataset.subset(locations([in_4326("utm31", 0, 0)], [2016], crs=4326))


@pytest.mark.skipif(not os.environ.get("ARCTICA_NETWORK_TESTS"), reason="needs network")
def test_tessera_live():
    dataset = TesseraEmbeddingDataset()
    assert dataset.dim == 128
    assert dataset.years == list(range(2017, 2026))
    # Lower Saxony (TreeSatAI area), where v1.0 covers 2017.
    points = [Point(9.9 + 0.05 * i, 52.5) for i in range(4)] + [Point(5.3, 52.1)]
    out = dataset.subset(locations(points * 2, [2017] * 5 + [2020] * 5, crs=4326))
    assert out.sizes["band"] == 128
    assert list(out["sample"]) == list(range(10))
    assert set(out["crs"].values) == {"EPSG:32631", "EPSG:32632"}
    assert np.isfinite(out.values).all()
