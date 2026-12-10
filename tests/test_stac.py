from collections.abc import Sequence
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import xarray as xr
from affine import Affine
from rasterio.errors import RasterioIOError
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry
from stac_catalog import Item, write

from arctica_bench.benchmarks import MockBenchmark
from arctica_bench.embeddings import StacCOGEmbeddingDataset, stac
from arctica_bench.heads import KNNHead
from arctica_bench.run import run

DIM, SIZE, RES = 4, 40, 10.0
SCALE, OFFSET = 2.0, 1.0
NODATA = -9999.0
# Grid name -> (CRS, top-left corner).
GRIDS = {
    "A": ("EPSG:32631", (600000.0, 5800000.0)),
    "B": ("EPSG:32632", (400000.0, 5800000.0)),
    # Overlaps the right half of A, listed after it.
    "C": ("EPSG:32631", (600200.0, 5800000.0)),
}


def raw(key: int) -> np.ndarray:
    b, r, c = np.indices((DIM, SIZE, SIZE))
    return (1000 * key + 100 * b + r + 0.01 * c).astype(np.float32)


# (grid, year) -> key of its values; A 2017 also has missing pixels.
KEYS = {("A", 2017): 0, ("A", 2018): 1, ("B", 2017): 2, ("C", 2017): 3}


def values(grid: str, year: int) -> np.ndarray:
    v = raw(KEYS[(grid, year)])
    if (grid, year) == ("A", 2017):
        v[:, 5, 5] = np.nan  # no embedding
        v[2, 6, 6] = np.nan  # one band missing
        v[:, 7, 7] = NODATA
    return v


def expected(grid: str, year: int, row: int, col: int) -> np.ndarray:
    return values(grid, year)[:, row, col] * SCALE + OFFSET


def centre(grid: str, row: int, col: int, crs: str = "EPSG:4326") -> Point:
    src, (x0, y0) = GRIDS[grid]
    x, y = x0 + RES * (col + 0.5), y0 - RES * (row + 0.5)
    return Point(pyproj.Transformer.from_crs(src, crs, always_xy=True).transform(x, y))


def cell_box(grid: str, r0: int, c0: int, r1: int, c1: int) -> BaseGeometry:
    """Polygon (in the grid's CRS) covering rows r0..r1-1 and cols c0..c1-1, with margin."""
    _, (x0, y0) = GRIDS[grid]
    return box(
        x0 + RES * (c0 + 0.1), y0 - RES * (r1 - 0.1), x0 + RES * (c1 - 0.1), y0 - RES * (r0 + 0.1)
    )


def locations(geoms: Sequence[BaseGeometry], years: list[int], crs: str = "EPSG:4326"):
    return gpd.GeoDataFrame({"year": years}, geometry=geoms, crs=crs)


def items(collection_of_c: str = "tiles", dim_of_c: int = DIM) -> list[Item]:
    out = []
    for grid, year in KEYS:
        crs, (x0, y0) = GRIDS[grid]
        v = values(grid, year)
        if grid == "C":
            v = np.resize(v, (dim_of_c, SIZE, SIZE))
        out.append(
            Item(
                path=f"tiles/{grid}/{year}.tif",
                collection="tiles" if grid != "C" else collection_of_c,
                year=year,
                crs=crs,
                transform=Affine(RES, 0.0, x0, 0.0, -RES, y0),
                values=v,
                nodata=NODATA if (grid, year) == ("A", 2017) else None,
                scale=[SCALE] * len(v),
                offset=[OFFSET] * len(v),
            )
        )
    return out


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("stac")
    write(root, items())
    return root


@pytest.fixture(scope="module")
def dataset(root: Path) -> StacCOGEmbeddingDataset:
    return StacCOGEmbeddingDataset(
        root / "catalog.parquet",
        name="synthetic",
        block=(16, 16),  # the COGs' tiling, see `stac_catalog.write`
    )


def test_metadata(dataset: StacCOGEmbeddingDataset):
    assert dataset.years == [2017, 2018]
    assert dataset.dim == DIM
    assert dataset.name == "synthetic"
    assert len(dataset.items) == len(KEYS)


def test_points_across_items_keep_sample_order(dataset: StacCOGEmbeddingDataset):
    cells = [("B", 2017, 3, 4), ("A", 2018, 20, 1), ("A", 2017, 30, 2), ("B", 2017, 39, 39)]
    out = dataset.subset(
        locations([centre(g, r, c) for g, _, r, c in cells], [y for _, y, _, _ in cells])
    )
    assert out.dims == ("pixel", "band")
    assert out.dtype == np.float32
    assert list(out["sample"]) == [0, 1, 2, 3]
    assert list(out["year"]) == [2017, 2018, 2017, 2017]
    assert list(out["crs"]) == ["EPSG:32632", "EPSG:32631", "EPSG:32631", "EPSG:32632"]
    assert out.attrs["dataset"] == "synthetic"
    assert list(out.attrs["missing_pixels"]) == [0, 0, 0, 0]
    for i, (grid, year, row, col) in enumerate(cells):
        np.testing.assert_allclose(out[i], expected(grid, year, row, col), rtol=1e-6)
        point = centre(grid, row, col, crs=GRIDS[grid][0])
        assert (float(out["x"][i]), float(out["y"][i])) == pytest.approx((point.x, point.y))


@pytest.mark.parametrize("failures", [stac.READ_ATTEMPTS - 1, stac.READ_ATTEMPTS])
def test_failed_tile_reads_are_retried(
    monkeypatch: pytest.MonkeyPatch, dataset: StacCOGEmbeddingDataset, failures: int
):
    """A tile download cut off mid-way (a `RasterioIOError`) is read again a few times."""
    read_once = StacCOGEmbeddingDataset._read_window_once
    calls = []

    def flaky(self: StacCOGEmbeddingDataset, *args: Any) -> tuple[xr.DataArray, float | None]:
        calls.append(None)
        if len(calls) <= failures:
            raise RasterioIOError("TIFFReadEncodedTile() failed.")
        return read_once(self, *args)

    monkeypatch.setattr(StacCOGEmbeddingDataset, "_read_window_once", flaky)
    monkeypatch.setattr(stac.time, "sleep", lambda seconds: None)
    locs = locations([centre("A", 3, 4)], [2017])
    if failures < stac.READ_ATTEMPTS:
        np.testing.assert_allclose(dataset.subset(locs)[0], expected("A", 2017, 3, 4), rtol=1e-6)
    else:
        with pytest.raises(RasterioIOError):
            dataset.subset(locs)
    assert len(calls) == min(failures + 1, stac.READ_ATTEMPTS)


def test_reprojects_locations(dataset: StacCOGEmbeddingDataset):
    point = centre("A", 12, 13, crs="EPSG:3857")
    out = dataset.subset(locations([point], [2018], crs="EPSG:3857"))
    np.testing.assert_allclose(out[0], expected("A", 2018, 12, 13), rtol=1e-6)


def test_polygon_selects_inner_pixels_row_major(dataset: StacCOGEmbeddingDataset):
    # Spans the tile boundary at row/col 16, so it is read from four tiles.
    polygon = cell_box("A", 14, 15, 18, 17)
    out = dataset.subset(locations([polygon], [2018], crs="EPSG:32631"))
    cells = [(r, c) for r in range(14, 18) for c in range(15, 17)]
    assert out.sizes["pixel"] == len(cells)
    for i, (r, c) in enumerate(cells):
        np.testing.assert_allclose(out[i], expected("A", 2018, r, c), rtol=1e-6)


def test_sub_pixel_polygon_takes_centroid_pixel(dataset: StacCOGEmbeddingDataset):
    p = centre("A", 9, 9, crs="EPSG:32631")
    out = dataset.subset(
        locations([box(p.x - 1, p.y - 1, p.x + 1, p.y + 1)], [2018], crs="EPSG:32631")
    )
    assert out.sizes["pixel"] == 1
    np.testing.assert_allclose(out[0], expected("A", 2018, 9, 9), rtol=1e-6)


def test_missing_pixels_are_dropped_and_counted(dataset: StacCOGEmbeddingDataset):
    geoms = [
        centre("A", 5, 5),  # NaN in every band
        centre("A", 6, 6),  # NaN in one band
        centre("A", 7, 7),  # nodata
        centre("A", 8, 8),  # valid
        Point(0.0, 0.0),  # outside every footprint
        centre("B", 1, 1),  # B has no 2018 item
        box(0.0, 0.0, 0.1, 0.1),  # polygon outside every footprint: count unknown
    ]
    years = [2017, 2017, 2017, 2017, 2017, 2018, 2017]
    out = dataset.subset(locations(geoms, years))
    assert list(out["sample"]) == [3]
    assert list(out.attrs["missing_pixels"]) == [1, 1, 1, 0, 1, 1, 0]


def test_polygon_beyond_item_edge_counts_outer_pixels(dataset: StacCOGEmbeddingDataset):
    # Rows 38..41 of B: two inside the item, two beyond it.
    polygon = cell_box("B", 38, 10, 42, 11)
    out = dataset.subset(locations([polygon], [2017], crs="EPSG:32632"))
    assert out.sizes["pixel"] == 2
    assert list(out.attrs["missing_pixels"]) == [2]


def test_first_item_wins_where_items_overlap(dataset: StacCOGEmbeddingDataset):
    # Column 30 of A is column 10 of C; A comes first in the catalog.
    out = dataset.subset(locations([centre("A", 20, 30)], [2017]))
    np.testing.assert_allclose(out[0], expected("A", 2017, 20, 30), rtol=1e-6)


def test_each_tile_is_read_once(dataset: StacCOGEmbeddingDataset, monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[int, int]] = []
    read = dataset._read

    def counting(item: int, rows: np.ndarray, cols: np.ndarray, sample: np.ndarray):
        calls.append((item, len(rows)))
        return read(item, rows, cols, sample)

    monkeypatch.setattr(dataset, "_read", counting)
    # Three points in A 2018's first tile, one in its last, one in B.
    geoms = [centre("A", r, c) for r, c in [(0, 0), (3, 9), (15, 15), (39, 39)]]
    geoms.append(centre("B", 1, 1))
    out = dataset.subset(locations(geoms, [2018, 2018, 2018, 2018, 2017]))
    assert list(out["sample"]) == [0, 1, 2, 3, 4]
    assert sorted(n for _, n in calls) == [1, 1, 3]


def test_no_locations_give_empty_result(dataset: StacCOGEmbeddingDataset):
    out = dataset.subset(locations([Point(0.0, 0.0)], [2017]))
    assert out.sizes == {"pixel": 0, "band": DIM}
    assert {"sample", "x", "y", "year", "crs"} <= set(out.coords)
    assert list(out.attrs["missing_pixels"]) == [1]


def test_unavailable_year_raises(dataset: StacCOGEmbeddingDataset):
    with pytest.raises(ValueError, match="2016"):
        dataset.subset(locations([centre("A", 1, 1)], [2016]))


def test_collections_filter(tmp_path: Path):
    write(tmp_path, items(collection_of_c="other", dim_of_c=DIM + 1))
    catalog = tmp_path / "catalog.parquet"
    with pytest.raises(ValueError, match="number of bands"):
        StacCOGEmbeddingDataset(catalog)
    with pytest.raises(ValueError, match="not in the catalog"):
        StacCOGEmbeddingDataset(catalog, collections=["nope"])
    other = StacCOGEmbeddingDataset(catalog, collections=["other"])
    assert other.dim == DIM + 1
    assert other.years == [2017]
    out = other.subset(locations([centre("C", 2, 3)], [2017]))
    assert out.sizes == {"pixel": 1, "band": DIM + 1}


def test_grid_mismatch_with_catalog_raises(tmp_path: Path):
    write(tmp_path, items())
    catalog = gpd.read_parquet(tmp_path / "catalog.parquet")
    catalog["proj:transform"] = [
        [RES, 0.0, x + RES, 0.0, -RES, y, 0.0, 0.0, 1.0] for x, y in (GRIDS[g][1] for g, _ in KEYS)
    ]
    catalog.to_parquet(tmp_path / "catalog.parquet")
    dataset = StacCOGEmbeddingDataset(tmp_path / "catalog.parquet")
    with pytest.raises(ValueError, match="does not match"):
        dataset.subset(locations([centre("A", 10, 10)], [2018]))


def test_runs_through_run(tmp_path: Path):
    """A coarse lon/lat grid covering the mock benchmark's points plugs into `run` unchanged."""
    rng = np.random.default_rng(0)
    item = Item(
        path="coarse/2020.tif",
        collection="coarse",
        year=2020,
        crs="EPSG:4326",
        transform=Affine(0.25, 0.0, 5.0, 0.0, -0.25, 56.0),
        values=rng.standard_normal((DIM, 40, 48)).astype(np.float32),
    )
    write(tmp_path, [item])
    dataset = StacCOGEmbeddingDataset(tmp_path / "catalog.parquet")
    metrics = run(dataset, MockBenchmark(n_samples=60), KNNHead())
    assert set(metrics) == {"accuracy", "f1_macro"}


@pytest.mark.parametrize(
    ("href", "catalog", "expected"),
    [
        ("../tiles/A/2017.tif", "/data/stac/catalog.parquet", "/data/tiles/A/2017.tif"),
        ("tiles/A/2017.tif", "/data/catalog.parquet", "/data/tiles/A/2017.tif"),
        ("./tiles/A/2017.tif", "/data/catalog.parquet", "/data/tiles/A/2017.tif"),
        (
            "../tiles/A/2017.tif",
            "https://huggingface.co/datasets/o/r/resolve/refs%2Fpr%2F3/run/stac/catalog.parquet",
            "https://huggingface.co/datasets/o/r/resolve/refs%2Fpr%2F3/run/tiles/A/2017.tif",
        ),
        (
            "../tiles/A/2017.tif",
            "s3://bucket/run/stac/catalog.parquet",
            "s3://bucket/run/tiles/A/2017.tif",
        ),
        ("s3://other/A/2017.tif", "/data/catalog.parquet", "s3://other/A/2017.tif"),
        ("/elsewhere/A/2017.tif", "https://host/stac/catalog.parquet", "/elsewhere/A/2017.tif"),
    ],
)
def test_resolve_href(href: str, catalog: str, expected: str):
    assert stac.resolve_href(href, catalog) == expected


def test_relative_hrefs_resolve_against_catalog_href(root: Path, tmp_path: Path):
    """A copy of the catalog elsewhere still reads the COGs next to the published one."""
    copy = tmp_path / "copy.parquet"
    copy.write_bytes((root / "catalog.parquet").read_bytes())
    dataset = StacCOGEmbeddingDataset(copy, catalog_href=str(root / "catalog.parquet"))
    assert all(href.startswith(f"{root}/") for href in dataset.items["href"])
