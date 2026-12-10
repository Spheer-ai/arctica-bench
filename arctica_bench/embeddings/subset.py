"""Subsetting building blocks shared by the embedding datasets that read raster grids.

A dataset's `subset` follows the same steps whatever the format: expand each location to the
pixels it covers on a grid (`locate_pixels`), batch those pixels by the block the format
fetches as a unit (`group_by_block`: a Zarr shard, a COG tile), read each batch once on a
thread pool (`read_groups`), and drop the pixels read without a valid embedding
(`drop_invalid`). Only the read itself is format-specific.
"""

import math
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
import xarray as xr
from jaxtyping import Bool, Float, Int, Shaped
from odc.geo.geobox import GeoBox
from shapely.geometry.base import BaseGeometry

from arctica_bench.schemas import Pixels

# Reads one batch of pixels: given its group key and the positions of its pixels in the full
# request, returns their embeddings, dims `("pixel", "band")`, with a boolean `valid` coord.
ReadGroup = Callable[[tuple, Int[np.ndarray, " pixel"]], xr.DataArray]


def _span(lo: float, hi: float) -> tuple[int, int]:
    """First and last pixel index touched by the continuous range [`lo`, `hi`]."""
    first = math.floor(lo)
    return first, max(first, math.ceil(hi) - 1)


def pixel_centres(
    geobox: GeoBox, rows: Int[np.ndarray, " pixel"], cols: Int[np.ndarray, " pixel"]
) -> tuple[Float[np.ndarray, " pixel"], Float[np.ndarray, " pixel"]]:
    """Pixel-centre x and y in the grid's CRS (the transform must be axis-aligned)."""
    a = geobox.affine
    return a.c + a.a * (cols + 0.5), a.f + a.e * (rows + 0.5)


def pixels_covered(
    geom: BaseGeometry | None, geobox: GeoBox
) -> tuple[Int[np.ndarray, " pixel"], Int[np.ndarray, " pixel"]]:
    """Rows and columns of the pixels `geom` covers, row-major, possibly beyond the grid.

    `geom` is in the grid's CRS. A point covers the pixel it falls in; a polygon the pixels
    whose centre lies inside it, or, if it is smaller than a pixel, the pixel containing its
    centroid. An empty geometry covers none.
    """
    none = np.empty(0, dtype=np.int64)
    if geom is None or geom.is_empty:
        return none, none
    minx, miny, maxx, maxy = geom.bounds
    corners = [~geobox.affine @ xy for xy in ((minx, miny), (maxx, maxy))]
    # Inclusive pixel ranges; a bound exactly on a pixel edge doesn't reach the next pixel.
    (c0, c1), (r0, r1) = (_span(*sorted(v)) for v in zip(*corners, strict=True))
    rows, cols = np.mgrid[r0 : r1 + 1, c0 : c1 + 1].reshape(2, -1)
    if geom.geom_type == "Point":
        return rows, cols
    xs, ys = pixel_centres(geobox, rows, cols)
    inside: Bool[np.ndarray, " pixel"] = shapely.contains_xy(geom, xs, ys)
    if inside.any():
        return rows[inside], cols[inside]
    # Smaller than a pixel: the pixel containing the centroid, which lies within the bounds.
    col, row = ~geobox.affine @ (geom.centroid.x, geom.centroid.y)
    return np.array([math.floor(row)]), np.array([math.floor(col)])


def locate_pixels(
    geoms: Shaped[np.ndarray, " sample"], geobox: GeoBox
) -> tuple[
    Int[np.ndarray, " pixel"],
    Int[np.ndarray, " pixel"],
    Int[np.ndarray, " pixel"],
    Int[np.ndarray, " sample"],
]:
    """The pixels on `geobox` covered by each of `geoms` (shapely, in its CRS), as flat arrays.

    Returns `(sample, rows, cols, missing)`: for each pixel within the grid the position of its
    geometry in `geoms` and its row and column, row-major within a geometry, and per geometry
    the number of its pixels lying beyond the grid.
    """
    ny, nx = geobox.shape
    missing: Int[np.ndarray, " sample"] = np.zeros(len(geoms), dtype=np.int64)
    found: list[tuple[int, Int[np.ndarray, " pixel"], Int[np.ndarray, " pixel"]]] = []
    for i, geom in enumerate(geoms):
        rows, cols = pixels_covered(geom, geobox)
        inside = (rows >= 0) & (rows < ny) & (cols >= 0) & (cols < nx)
        missing[i] = np.count_nonzero(~inside)
        if inside.any():
            found.append((i, rows[inside], cols[inside]))
    empty = np.empty(0, dtype=np.int64)
    if not found:
        return empty, empty, empty, missing
    sample = np.concatenate([np.full(len(rows), i) for i, rows, _ in found])
    rows = np.concatenate([rows for _, rows, _ in found])
    cols = np.concatenate([cols for _, _, cols in found])
    return sample, rows, cols, missing


def group_by_block(
    keys: Shaped[np.ndarray, " pixel"],
    rows: Int[np.ndarray, " pixel"],
    cols: Int[np.ndarray, " pixel"],
    block: tuple[int, int],
) -> dict[tuple, Int[np.ndarray, " pixel"]]:
    """Positions of the pixels per `(key, block row, block col)`, each group read as one.

    `keys` tells apart pixels of different arrays or files (a year, a COG), `block` is the
    `(height, width)` of the unit the format fetches.
    """
    bh, bw = block
    groups: dict[tuple, list[int]] = defaultdict(list)
    keyed = zip(keys.tolist(), (rows // bh).tolist(), (cols // bw).tolist(), strict=True)
    for p, group in enumerate(keyed):
        groups[group].append(p)
    return {group: np.array(members) for group, members in groups.items()}


def read_groups(
    groups: dict[tuple, Int[np.ndarray, " pixel"]], read: ReadGroup, max_workers: int
) -> xr.DataArray:
    """Read every group with `read` on a thread pool; the pixels come back in request order."""

    def read_one(item: tuple[tuple, Int[np.ndarray, " pixel"]]) -> xr.DataArray:
        group, idx = item
        return read(group, idx).assign_coords(order=("pixel", idx))

    with ThreadPoolExecutor(max_workers) as pool:
        parts = list(pool.map(read_one, groups.items()))
    out = xr.concat(parts, dim="pixel")
    return out.isel(pixel=np.argsort(out["order"].values)).drop_vars("order")


def drop_invalid(pixels: xr.DataArray, missing: Int[np.ndarray, " sample"]) -> Pixels:
    """Drop the pixels whose `valid` coord is false, counting them into `missing` in place."""
    valid = pixels["valid"].values
    np.add.at(missing, pixels["sample"].values[~valid], 1)
    return pixels.isel(pixel=valid).drop_vars("valid")


def empty_pixels(
    band: Shaped[np.ndarray, " band"], **coords: Shaped[np.ndarray, " pixel"]
) -> Pixels:
    """A `Pixels` array without pixels: the standard coords plus `coords`, all empty."""
    empty: Float[np.ndarray, " pixel"] = np.empty(0)
    return xr.DataArray(
        np.empty((0, len(band)), dtype=np.float32),
        dims=("pixel", "band"),
        coords={
            "sample": ("pixel", empty.astype(np.int64)),
            "x": ("pixel", empty),
            "y": ("pixel", empty),
            "year": ("pixel", empty.astype(np.int64)),
            **{name: ("pixel", values) for name, values in coords.items()},
            "band": band,
        },
    )
