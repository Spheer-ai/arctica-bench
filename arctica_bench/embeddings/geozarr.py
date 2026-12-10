from typing import Any

import numpy as np
import xarray as xr
import zarr
from affine import Affine
from jaxtyping import Bool, Float, Int
from odc.geo.geobox import GeoBox
from zarr.abc.store import Store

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


def s3_storage_options(
    store: str, storage_options: dict[str, Any] | None, max_workers: int
) -> dict[str, Any] | None:
    """Storage options for `store`: for `s3://`, anonymous access unless `storage_options` is
    given, and a connection pool as large as the thread pool.

    botocore keeps 10 connections per client by default, which caps the reads in flight at 10
    however many threads there are. Reading scattered points is latency-bound (a 2.5 MB chunk
    takes ~2 s from outside us-west-2), so this cap made reads ~8x slower than they need be.
    """
    if not store.startswith("s3://"):
        return storage_options
    options: dict[str, Any] = {"anon": True} if storage_options is None else dict(storage_options)
    config: dict[str, Any] = dict(options.get("config_kwargs") or {})
    config.setdefault("max_pool_connections", max_workers)
    return options | {"config_kwargs": config}


class GeoZarrEmbeddingDataset(EmbeddingDataset):
    """Per-pixel embeddings stored in a GeoZarr group, read lazily from local disk or the cloud.

    The group follows the `proj:`, `spatial:` and `geoemb:` Zarr conventions: one embedding
    array with a time (year), band and two spatial dimensions, a `time` array of years, an
    optional `band` array of band names, and group attributes with the CRS, the affine
    transform and the quantization. `AlphaEarthEmbeddingDataset` builds on it, and
    `UTMZoneEmbeddingDataset` (behind `TesseraEmbeddingDataset`) opens one per UTM zone.

    The store is opened with xarray, without dask (`chunks=None`) and without the x/y
    coordinate arrays: at global 10 m scale the dask graph alone has ~10⁹ chunks and the
    coordinates are tens of MB. Pixel positions come from the CRS and affine transform (an
    odc-geo `GeoBox`) instead. The pixels of all locations are grouped by year and shard and
    each group is fetched with one pointwise read, so zarr reads each shard index once and only
    the inner chunks holding a requested pixel.

    Remote stores must support listing (e.g. `s3://`, not plain `https://`), since xarray
    discovers the group's arrays by listing it. `group` selects a subgroup of the store, and
    `quantization` overrides the group's `geoemb:quantization` attribute (for stores that keep it
    on the root group only). `dim` keeps only the first `dim` bands, for Matryoshka embeddings
    whose leading bands form a smaller embedding; zarr then reads only the chunks holding them.
    Up to `max_workers` groups are read at once; for `s3://` stores the connection pool is sized
    to match (see `s3_storage_options`).
    """

    def __init__(
        self,
        store: str | Store,
        variable: str = "embeddings",
        name: str | None = None,
        storage_options: dict[str, Any] | None = None,
        consolidated: bool | None = False,
        max_workers: int = 64,
        group: str | None = None,
        quantization: dict[str, Any] | None = None,
        dim: int | None = None,
    ) -> None:
        if isinstance(store, str):
            name = name or store.rstrip("/").rsplit("/", 1)[-1]
            storage_options = s3_storage_options(store, storage_options, max_workers)
        self.name = name or variable
        self.max_workers = max_workers

        # The georeferencing lives in the group attributes, which `open_dataarray` drops.
        ds = xr.open_dataset(
            store,  # pyright: ignore[reportArgumentType]  # zarr stores are accepted at runtime
            engine="zarr",
            group=group,
            decode_coords=True,
            chunks=None,
            consolidated=consolidated,
            create_default_indexes=False,
            drop_variables=["x", "y"],
            storage_options=storage_options,
        )
        attrs = ds.attrs
        y_dim, x_dim = attrs.get("spatial:dimensions", ["y", "x"])
        (time_dim,) = set(ds[variable].dims) - {y_dim, x_dim, "band"}

        def standardise(da: xr.DataArray) -> xr.DataArray:
            dims = ("time", "band", "y", "x") if "band" in da.dims else ("time", "y", "x")
            renamed = da.rename({time_dim: "time", y_dim: "y", x_dim: "x"})
            return renamed.set_xindex("time").transpose(*dims)

        self.data = standardise(ds[variable])
        if dim is not None:
            if not 0 < dim <= self.data.sizes["band"]:
                raise ValueError(f"dim must be in 1..{self.data.sizes['band']}, got {dim}")
            self.data = self.data.isel(band=slice(0, dim))

        self.geobox = GeoBox(
            (self.data.sizes["y"], self.data.sizes["x"]),
            Affine(*attrs["spatial:transform"][:6]),
            attrs.get("proj:code") or attrs.get("proj:wkt2"),
        )
        if not self.geobox.axis_aligned:
            raise NotImplementedError("rotated or sheared transforms are not supported")
        if self.geobox.crs is None:
            raise ValueError("store has no CRS (proj:code or proj:wkt2 attribute)")
        self.crs = self.geobox.crs
        self.bounds = tuple(self.geobox.boundingbox)
        self.dim = self.data.sizes["band"]
        self._years = [int(y) for y in self.data["time"].values]

        # Group reads by shard: the unit zarr fetches an index for.
        encoding = ds[variable].encoding
        shape = encoding.get("shards") or encoding["chunks"]
        block = dict(zip(ds[variable].dims, shape, strict=True))
        self._block = (block[y_dim], block[x_dim])

        self._quantization = quantization or attrs.get("geoemb:quantization")
        method = (self._quantization or {}).get("method")
        if method not in (None, "signed_square", "signed_power", "per_pixel_scale"):
            raise NotImplementedError(f"unsupported quantization method {method!r}")
        # With a per-pixel scale, a non-finite scale marks a missing pixel; otherwise a raw
        # value equal to `nodata` in any band does.
        self.scales: xr.DataArray | None = None
        self.nodata = None
        if method == "per_pixel_scale":
            assert self._quantization is not None
            self.scales = standardise(ds[self._quantization["scale"]["array_name"]])
        else:
            self.nodata = (self._quantization or {}).get(
                "nodata", self.data.encoding.get("_FillValue")
            )

    @property
    def years(self) -> list[int]:
        return self._years

    def subset(self, locations: Locations) -> Pixels:
        validate_locations(locations, self.years)
        geoms = locations.geometry.to_crs(self.crs.to_wkt()).to_numpy()
        years: Int[np.ndarray, " sample"] = locations["year"].astype(int).to_numpy()

        # The pixels covered by each location, in row-major order within it. Those beyond the
        # grid count as missing, as do those read without a valid embedding.
        sample, rows, cols, missing = locate_pixels(geoms, self.geobox)
        attrs = {"crs": str(self.crs), "dataset": self.name, "missing_pixels": missing}
        if not len(sample):
            return empty_pixels(self.data["band"].values).assign_attrs(attrs)

        # Group reads by year and shard: the unit zarr fetches an index for.
        groups = group_by_block(years[sample], rows, cols, self._block)

        def read(group: tuple, idx: Int[np.ndarray, " pixel"]) -> xr.DataArray:
            return self._read(group[0], rows[idx], cols[idx], sample[idx])

        out = read_groups(groups, read, self.max_workers)
        return drop_invalid(out, missing).assign_attrs(attrs)

    def _read(
        self,
        year: int,
        rows: Int[np.ndarray, " pixel"],
        cols: Int[np.ndarray, " pixel"],
        sample: Int[np.ndarray, " pixel"],
    ) -> xr.DataArray:
        """Load and decode the pixels (`rows`, `cols`) of one year.

        `sample` becomes a coord, and a boolean `valid` coord marks the pixels with a valid
        embedding.
        """
        index = {"y": xr.DataArray(rows, dims="pixel"), "x": xr.DataArray(cols, dims="pixel")}
        raw = self.data.sel(time=year).isel(index).drop_vars("time").load()
        if self.scales is not None:
            scales = self.scales.sel(time=year).isel(index).drop_vars("time").load()
            valid: Bool[np.ndarray, " pixel"] = np.isfinite(scales.values)
            values = raw.astype(np.float32) * scales
        else:
            valid = ~(raw == self.nodata).any("band").values
            values = self._decode(raw)
        # Also catches NaN nodata (never equal to itself) and NaNs xarray masked from a fill.
        valid &= np.isfinite(values.transpose("pixel", "band").values).all(axis=1)
        xs, ys = pixel_centres(self.geobox, rows, cols)
        return (
            values.assign_coords(
                sample=("pixel", sample),
                x=("pixel", xs),
                y=("pixel", ys),
                year=("pixel", np.full(len(rows), year)),
                valid=("pixel", valid),
            )
        ).transpose("pixel", "band")

    def _decode(self, values: xr.DataArray) -> xr.DataArray:
        """Dequantize raw stored values without a per-pixel scale to float32.

        `signed_power` is `sign(q) * (|q| / 127.5) ** power`; `signed_square` is its power 2.
        """
        quantization = self._quantization or {}
        method = quantization.get("method")
        if method not in ("signed_square", "signed_power"):
            return values.astype(np.float32)
        power = 2.0 if method == "signed_square" else float(quantization["power"])
        q = values.astype(np.float32) / 127.5
        if power == 2.0:
            return q * abs(q)
        sign = xr.where(q < 0, np.float32(-1), np.float32(1))
        return sign * abs(q) ** np.float32(power)


class UTMZoneEmbeddingDataset(EmbeddingDataset):
    """Embeddings in one store with a GeoZarr group per 6° UTM zone (`utm01`…`utm60`).

    The root group holds the `geoemb:` attributes; each zone group is on its own UTM grid and is
    read by a `GeoZarrEmbeddingDataset`, opened on first use. Each location is read from the
    zone its representative point falls in, so a polygon straddling a zone border is read from
    one zone only. The `x` and `y` coords of the result are in that zone's CRS, given per pixel
    by a `crs` coord. Subclasses set `name`; `dim` keeps only the first `dim` bands (see
    `GeoZarrEmbeddingDataset`).
    """

    def __init__(
        self,
        store: str,
        storage_options: dict[str, Any] | None = None,
        max_workers: int = 64,
        dim: int | None = None,
    ) -> None:
        storage_options = s3_storage_options(store, storage_options, max_workers)
        self.store = store
        self.storage_options = storage_options
        self.max_workers = max_workers

        # The zone groups and root attributes, from the store's consolidated metadata.
        root = zarr.open_group(store, mode="r", storage_options=storage_options)
        attrs: dict[str, Any] = dict(root.attrs)
        self._quantization: dict[str, Any] = attrs["geoemb:quantization"]
        stored_dim = int(attrs["geoemb:dimensions"])
        if dim is not None and not 0 < dim <= stored_dim:
            raise ValueError(f"dim must be in 1..{stored_dim}, got {dim}")
        self._dim = dim
        self.dim = dim or stored_dim
        self._zone_groups = {name for name in root.group_keys() if name.startswith("utm")}
        time = root[f"{min(self._zone_groups)}/time"]
        assert isinstance(time, zarr.Array)
        self._years = [int(y) for y in np.asarray(time[:])]
        self._zones: dict[str, GeoZarrEmbeddingDataset] = {}

    @property
    def years(self) -> list[int]:
        return self._years

    def subset(self, locations: Locations) -> Pixels:
        validate_locations(locations, self.years)
        lon: Float[np.ndarray, " sample"] = (
            locations.geometry.to_crs("EPSG:4326").representative_point().x.to_numpy()
        )
        zones = np.full(len(lon), "", dtype=object)
        known = np.isfinite(lon)
        numbers = np.clip(np.floor((lon[known] + 180) / 6).astype(int) + 1, 1, 60)
        zones[known] = [f"utm{z:02d}" for z in numbers]

        # A point outside the store's zones misses its one pixel; a polygon there, an unknown
        # number (counted as none, although the location still gets no pixels).
        is_point = (locations.geom_type == "Point").to_numpy()
        missing: Int[np.ndarray, " sample"] = np.zeros(len(locations), dtype=np.int64)
        missing[~np.isin(zones, list(self._zone_groups)) & is_point] = 1
        parts: list[xr.DataArray] = []
        for zone in sorted(set(zones[known]) & self._zone_groups):
            idx: Int[np.ndarray, " sample"] = np.flatnonzero(zones == zone)
            dataset = self._zone(zone)
            pixels = dataset.subset(locations.iloc[idx])
            missing[idx] = pixels.attrs["missing_pixels"]
            n = pixels.sizes["pixel"]
            parts.append(
                pixels.assign_coords(
                    sample=("pixel", idx[pixels["sample"].values]),
                    crs=("pixel", np.full(n, str(dataset.crs), dtype=object)),
                )
            )
        attrs = {"dataset": self.name, "missing_pixels": missing}
        parts = [p for p in parts if p.sizes["pixel"]]
        if not parts:
            empty = empty_pixels(np.arange(self.dim), crs=np.empty(0, dtype=object))
            return empty.assign_attrs(attrs)
        out = xr.concat(parts, dim="pixel")
        out = out.isel(pixel=np.argsort(out["sample"].to_numpy(), kind="stable"))
        return out.drop_attrs().assign_attrs(attrs)

    def _zone(self, zone: str) -> GeoZarrEmbeddingDataset:
        if zone not in self._zones:
            self._zones[zone] = GeoZarrEmbeddingDataset(
                self.store,
                name=self.name,
                storage_options=self.storage_options,
                consolidated=None,
                max_workers=self.max_workers,
                group=zone,
                quantization=self._quantization,
                dim=self._dim,
            )
        return self._zones[zone]
