import posixpath
import time
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rioxarray
import xarray as xr
from affine import Affine
from jaxtyping import Bool, Int
from odc.geo.geobox import GeoBox
from rasterio.errors import RasterioIOError

from arctica_bench.embeddings.base import EmbeddingDataset, validate_locations
from arctica_bench.embeddings.subset import (
    drop_invalid,
    empty_pixels,
    group_by_block,
    locate_pixels,
    pixel_centres,
    read_groups,
)
from arctica_bench.schemas import Locations, Pixels

# Attempts per tile read. GDAL retries failed HTTP requests itself (`GDAL_HTTP_MAX_RETRY`), but
# not a response that ends early: the Hugging Face CDN now and then cuts off a large (50-90 MB)
# tile mid-download, which GDAL reports as a `RasterioIOError`.
READ_ATTEMPTS = 3


def resolve_href(href: str, catalog: str) -> str:
    """`href` made absolute: a relative href resolves against the folder of `catalog`.

    `catalog` is a URL (any scheme, e.g. `https://` or `s3://`) or a local path. An absolute
    href, with a scheme or an absolute path, is returned unchanged.
    """
    if "://" in href or href.startswith("/"):
        return href
    scheme, sep, path = catalog.rpartition("://")
    return scheme + sep + posixpath.normpath(posixpath.join(posixpath.dirname(path), href))


class StacCOGEmbeddingDataset(EmbeddingDataset):
    """Per-pixel embeddings stored as Cloud-Optimized GeoTIFFs, indexed by a STAC catalog.

    Each STAC item is one year of one tile: a COG with one band per embedding dimension, on the
    item's own grid and CRS. The catalog is a stac-geoparquet file whose items carry the
    `proj:` (`proj:code`, `proj:shape`, `proj:transform`) and `raster:bands` extensions and a
    `start_datetime` (or `datetime`) giving the year. All items must have the same number of
    bands. A pixel is missing when any of its bands is NaN or equals the COG's nodata value.

    Each location is read from the first item of its year whose footprint contains its
    representative point; pixels of a polygon reaching beyond that item count as missing. The
    pixels of all locations are grouped by item and COG tile (`block`, the files' internal
    tiling: it only steers batching, so a wrong value costs speed, not correctness) and each
    tile is fetched once, on a thread pool. The `x` and `y` coords of the result are in the
    item's CRS, given per pixel by a `crs` coord.

    `collections` limits the catalog to those STAC collections. Relative asset hrefs resolve
    against the catalog's folder; `catalog_href` gives the catalog's published location (a URL
    or path) when `catalog` is a downloaded copy of it. `gdal_env` holds GDAL config options
    for reading the COGs (e.g. `GDAL_HTTP_HEADERS`).
    """

    def __init__(
        self,
        catalog: str | Path,
        name: str = "stac_cog",
        asset: str = "embeddings",
        collections: Sequence[str] | None = None,
        catalog_href: str | None = None,
        gdal_env: dict[str, str] | None = None,
        block: tuple[int, int] = (512, 512),
        max_workers: int = 16,
    ) -> None:
        self.name = name
        self.block = block
        self.max_workers = max_workers
        self._gdal_env = gdal_env or {}

        items = gpd.read_parquet(catalog).to_crs("EPSG:4326")
        if collections is not None:
            unknown = set(collections) - set(items["collection"])
            if unknown:
                raise ValueError(f"collections {sorted(unknown)} not in the catalog")
            items = items[items["collection"].isin(collections)]
        if items.empty:
            raise ValueError("the catalog has no items")
        items = items.reset_index(drop=True)

        assets: list[dict] = [a[asset] for a in items["assets"]]
        bands: list[list[dict]] = [list(a["raster:bands"]) for a in assets]
        dims = {(c, len(b)) for c, b in zip(items["collection"], bands, strict=True)}
        if len({d for _, d in dims}) > 1:
            raise ValueError(f"items differ in their number of bands: {sorted(dims)}")
        self.dim = len(bands[0])
        # Per-band scale and offset from `raster:bands`, the same for every item.
        scale_offset = {
            tuple((band.get("scale", 1.0), band.get("offset", 0.0)) for band in b) for b in bands
        }
        if len(scale_offset) > 1:
            raise ValueError("items differ in their band scales or offsets")
        scale, offset = np.array(scale_offset.pop(), dtype=np.float32).T
        self._scale = xr.DataArray(scale, dims="band")
        self._offset = xr.DataArray(offset, dims="band")

        base = str(catalog) if catalog_href is None else catalog_href
        hrefs = [resolve_href(a["href"], base) for a in assets]
        # STAC items covering a period have a null `datetime` and a `start_datetime`.
        time = pd.Series(pd.NaT, index=items.index, dtype="datetime64[us, UTC]")
        for column in ("datetime", "start_datetime"):
            if column in items.columns:
                time = time.fillna(pd.Series(pd.to_datetime(items[column], utc=True)))
        self.items = gpd.GeoDataFrame(
            {
                "id": items["id"],
                "collection": items["collection"],
                "year": time.dt.year.astype(int),
                "href": hrefs,
            },
            geometry=items.geometry,
            crs=items.crs,
        )
        self._geoboxes = [
            GeoBox(tuple(shape), Affine(*transform[:6]), code)
            for shape, transform, code in zip(
                items["proj:shape"], items["proj:transform"], items["proj:code"], strict=True
            )
        ]
        if not all(g.axis_aligned for g in self._geoboxes):
            raise NotImplementedError("rotated or sheared transforms are not supported")
        self._years = sorted(int(y) for y in self.items["year"].unique())

    @property
    def years(self) -> list[int]:
        return self._years

    def subset(self, locations: Locations) -> Pixels:
        validate_locations(locations, self.years)
        n = len(locations)
        years: Int[np.ndarray, " sample"] = locations["year"].astype(int).to_numpy()
        item = self._assign(locations, years)

        # A point outside every footprint misses its one pixel; a polygon there, an unknown
        # number (counted as none, although the location still gets no pixels).
        is_point = (locations.geom_type == "Point").to_numpy()
        missing: Int[np.ndarray, " sample"] = np.zeros(n, dtype=np.int64)
        missing[(item < 0) & is_point] = 1

        # The pixels of every location on its item's grid, flattened over all items.
        parts: list[tuple[int, Int[np.ndarray, " pixel"], np.ndarray, np.ndarray]] = []
        for i in np.unique(item[item >= 0]):
            idx: Int[np.ndarray, " sample"] = np.flatnonzero(item == i)
            geobox = self._geoboxes[i]
            assert geobox.crs is not None
            geoms = locations.geometry.iloc[idx].to_crs(geobox.crs.to_wkt()).to_numpy()
            sample, rows, cols, beyond = locate_pixels(geoms, geobox)
            missing[idx] += beyond
            parts.append((i, idx[sample], rows, cols))
        attrs = {"dataset": self.name, "missing_pixels": missing}
        if not any(len(sample) for _, sample, _, _ in parts):
            empty = empty_pixels(np.arange(self.dim), crs=np.empty(0, dtype=object))
            return empty.assign_attrs(attrs)
        items = np.concatenate([np.full(len(s), i) for i, s, _, _ in parts])
        sample = np.concatenate([s for _, s, _, _ in parts])
        rows = np.concatenate([r for _, _, r, _ in parts])
        cols = np.concatenate([c for _, _, _, c in parts])

        def read(group: tuple, idx: Int[np.ndarray, " pixel"]) -> xr.DataArray:
            return self._read(group[0], rows[idx], cols[idx], sample[idx])

        groups = group_by_block(items, rows, cols, self.block)
        out = read_groups(groups, read, self.max_workers)
        out = out.isel(pixel=np.argsort(out["sample"].to_numpy(), kind="stable"))
        return drop_invalid(out, missing).assign_attrs(attrs)

    def _assign(
        self, locations: Locations, years: Int[np.ndarray, " sample"]
    ) -> Int[np.ndarray, " sample"]:
        """Per location, the first item of its year containing its representative point, or -1."""
        points = gpd.GeoDataFrame(
            {"year": years},
            geometry=locations.geometry.to_crs("EPSG:4326").representative_point().to_numpy(),
            crs="EPSG:4326",
        )
        footprints = gpd.GeoDataFrame(self.items[["year"]], geometry=self.items.geometry)
        hits = gpd.sjoin(points, footprints, predicate="within")
        hits = hits[hits["year_left"] == hits["year_right"]]
        item: Int[np.ndarray, " sample"] = np.full(len(locations), -1, dtype=np.int64)
        # Per sample, later items first, so that in a point in several items the first one is
        # written last.
        sample, right = hits.index.to_numpy(), np.asarray(hits["index_right"])
        order = np.lexsort((-right, sample))
        item[sample[order]] = right[order]
        return item

    def _read(
        self,
        item: int,
        rows: Int[np.ndarray, " pixel"],
        cols: Int[np.ndarray, " pixel"],
        sample: Int[np.ndarray, " pixel"],
    ) -> xr.DataArray:
        """Load the pixels (`rows`, `cols`) of one item, all within one COG tile.

        Reads the window spanning them (GDAL fetches the whole tile), then picks them out.
        `sample` becomes a coord, and a boolean `valid` coord marks the pixels with a valid
        embedding.
        """
        href, geobox = self.items["href"].iloc[item], self._geoboxes[item]
        r0, c0 = int(rows.min()), int(cols.min())
        window = {"y": slice(r0, int(rows.max()) + 1), "x": slice(c0, int(cols.max()) + 1)}
        raw, nodata = self._read_window(href, geobox, window)

        index = {
            "y": xr.DataArray(rows - r0, dims="pixel"),
            "x": xr.DataArray(cols - c0, dims="pixel"),
        }
        raw = raw.isel(index).drop_vars(["x", "y", "band", "spatial_ref"], errors="ignore")
        values: xr.DataArray = raw.astype(np.float32) * self._scale + self._offset
        valid: Bool[np.ndarray, " pixel"] = np.isfinite(
            values.transpose("pixel", "band").values
        ).all(axis=1)
        if nodata is not None and np.isfinite(nodata):
            valid &= ~(raw == nodata).any("band").values
        xs, ys = pixel_centres(geobox, rows, cols)
        crs = np.full(len(rows), str(geobox.crs), dtype=object)
        return values.assign_coords(
            sample=("pixel", sample),
            x=("pixel", xs),
            y=("pixel", ys),
            year=("pixel", np.full(len(rows), int(self.items["year"].iloc[item]))),
            crs=("pixel", crs),
            valid=("pixel", valid),
            band=np.arange(self.dim),
        ).transpose("pixel", "band")

    def _read_window(
        self, href: str, geobox: GeoBox, window: dict[str, slice]
    ) -> tuple[xr.DataArray, float | None]:
        """Load `window` of the COG at `href`, and its nodata value, retrying failed reads."""
        for attempt in range(READ_ATTEMPTS - 1):
            try:
                return self._read_window_once(href, geobox, window)
            except RasterioIOError:
                time.sleep(2**attempt)
        return self._read_window_once(href, geobox, window)

    def _read_window_once(
        self, href: str, geobox: GeoBox, window: dict[str, slice]
    ) -> tuple[xr.DataArray, float | None]:
        # A handle per read: GDAL datasets aren't thread-safe, and GDAL caches the header.
        with rasterio.Env(**self._gdal_env):  # pyright: ignore[reportArgumentType]
            cog = rioxarray.open_rasterio(href, chunks=None, cache=False, lock=False)
            assert isinstance(cog, xr.DataArray)
            try:
                if cog.rio.transform() != geobox.affine or cog.shape[1:] != geobox.shape:
                    raise ValueError(f"{href} does not match the grid its STAC item describes")
                nodata = cog.rio.nodata
                return cog.isel(window).load(), None if nodata is None else float(nodata)
            finally:
                cog.close()
