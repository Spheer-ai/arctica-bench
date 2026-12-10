import numpy as np
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox
from shapely.geometry import Point, box

from arctica_bench.embeddings.subset import (
    drop_invalid,
    empty_pixels,
    group_by_block,
    locate_pixels,
    pixels_covered,
    read_groups,
)

# 10 x 10 grid of unit pixels, top-left corner at (0, 10).
GRID = GeoBox((10, 10), Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0), "EPSG:3857")


def test_point_covers_its_pixel():
    rows, cols = pixels_covered(Point(2.5, 7.5), GRID)
    assert (list(rows), list(cols)) == ([2], [2])


def test_polygon_covers_centres_inside_row_major():
    rows, cols = pixels_covered(box(1.0, 7.0, 3.0, 9.0), GRID)
    assert list(zip(rows, cols, strict=True)) == [(1, 1), (1, 2), (2, 1), (2, 2)]


def test_polygon_bound_on_pixel_edge_does_not_reach_next_pixel():
    rows, cols = pixels_covered(box(1.0, 8.0, 2.0, 9.0), GRID)
    assert list(zip(rows, cols, strict=True)) == [(1, 1)]


def test_sub_pixel_polygon_covers_centroid_pixel():
    rows, cols = pixels_covered(box(4.1, 5.1, 4.2, 5.2), GRID)
    assert (list(rows), list(cols)) == ([4], [4])


def test_empty_geometry_covers_nothing():
    for geom in (None, Point()):
        rows, cols = pixels_covered(geom, GRID)
        assert len(rows) == len(cols) == 0


def test_locate_pixels_counts_pixels_beyond_grid():
    geoms = np.array([Point(0.5, 9.5), box(8.0, 8.0, 12.0, 9.0), Point(-5.0, 0.0)], dtype=object)
    sample, rows, cols, missing = locate_pixels(geoms, GRID)
    assert list(sample) == [0, 1, 1]
    assert list(zip(rows, cols, strict=True)) == [(0, 0), (1, 8), (1, 9)]
    assert list(missing) == [0, 2, 1]


def test_group_by_block():
    keys = np.array([2017, 2017, 2018, 2017])
    rows, cols = np.array([0, 3, 0, 5]), np.array([0, 3, 0, 0])
    groups = group_by_block(keys, rows, cols, (4, 4))
    assert {k: list(v) for k, v in groups.items()} == {
        (2017, 0, 0): [0, 1],
        (2018, 0, 0): [2],
        (2017, 1, 0): [3],
    }


def test_read_groups_restores_request_order_and_drop_invalid_counts():
    sample = np.array([0, 1, 1, 2])
    groups = {("a",): np.array([0, 3]), ("b",): np.array([1, 2])}

    def read(group: tuple, idx: np.ndarray) -> xr.DataArray:
        return xr.DataArray(
            idx[:, None].astype(np.float32),
            dims=("pixel", "band"),
            coords={"sample": ("pixel", sample[idx]), "valid": ("pixel", idx != 2)},
        )

    out = read_groups(groups, read, max_workers=2)
    assert list(out.values[:, 0]) == [0, 1, 2, 3]
    missing = np.zeros(3, dtype=np.int64)
    valid = drop_invalid(out, missing)
    assert list(valid["sample"]) == [0, 1, 2]
    assert "valid" not in valid.coords
    assert list(missing) == [0, 1, 0]


def test_empty_pixels():
    out = empty_pixels(np.arange(3), crs=np.empty(0, dtype=object))
    assert out.sizes == {"pixel": 0, "band": 3}
    assert {"sample", "x", "y", "year", "crs"} <= set(out.coords)
