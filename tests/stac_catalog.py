"""Write small synthetic embedding COGs and a stac-geoparquet catalog indexing them."""

from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox


@dataclass
class Item:
    """One COG: `values` of shape (band, y, x), its grid, and where it goes in the catalog."""

    path: str  # relative to the root, e.g. "tiles/A/2017.tif"
    collection: str
    year: int
    crs: str
    transform: Affine
    values: np.ndarray
    nodata: float | None = None
    scale: list[float] = field(default_factory=list)
    offset: list[float] = field(default_factory=list)

    @property
    def geobox(self) -> GeoBox:
        return GeoBox(self.values.shape[1:], self.transform, self.crs)


def write(root: Path, items: list[Item], block: int = 16) -> Path:
    """Write the COGs under `root` and the catalog to `root / "catalog.parquet"`.

    Asset hrefs are relative to the catalog's folder (`root`), as in published catalogs.
    """
    rows = []
    for i, item in enumerate(items):
        path = root / item.path
        path.parent.mkdir(parents=True, exist_ok=True)
        da = xr.DataArray(item.values, dims=("band", "y", "x"))
        da = da.rio.write_crs(item.crs).rio.write_transform(item.transform)
        if item.nodata is not None:
            da = da.rio.write_nodata(item.nodata)
        da.rio.to_raster(path, driver="COG", blocksize=block)
        n = item.values.shape[0]
        bands = [
            {
                "name": f"band_{b + 1}",
                "data_type": "float32",
                "scale": item.scale[b] if item.scale else 1.0,
                "offset": item.offset[b] if item.offset else 0.0,
            }
            for b in range(n)
        ]
        rows.append(
            {
                "id": f"item-{i}",
                "collection": item.collection,
                "assets": {"embeddings": {"href": item.path, "raster:bands": bands}},
                "proj:code": item.crs,
                "proj:shape": list(item.values.shape[1:]),
                "proj:transform": list(item.transform)[:6] + [0.0, 0.0, 1.0],
                "datetime": pd.NaT,
                "start_datetime": pd.Timestamp(f"{item.year}-01-01", tz="UTC"),
                "geometry": item.geobox.extent.to_crs("EPSG:4326").geom,
            }
        )
    catalog = root / "catalog.parquet"
    gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326").to_parquet(catalog)
    return catalog
