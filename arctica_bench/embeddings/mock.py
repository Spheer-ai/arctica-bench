import geopandas as gpd
import numpy as np
import xarray as xr

from arctica_bench.embeddings.base import EmbeddingDataset, validate_locations
from arctica_bench.schemas import Locations, Pixels


class MockEmbeddingDataset(EmbeddingDataset):
    """Random embeddings, one pixel per location, deterministic per location and year."""

    name = "mock"

    def __init__(self, dim: int = 16, seed: int = 42, years: list[int] | None = None) -> None:
        self.dim = dim
        self.seed = seed
        self._years = years or list(range(2017, 2026))

    @property
    def years(self) -> list[int]:
        return self._years

    def subset(self, locations: Locations) -> Pixels:
        validate_locations(locations, self.years)
        # Key on lon/lat so the same location gets the same embedding whatever its input CRS.
        locations = locations.to_crs("EPSG:4326")
        points = gpd.GeoSeries([geom.centroid for geom in locations.geometry])
        years = locations["year"].astype(int).to_numpy()
        data = np.empty((len(locations), self.dim), dtype=np.float32)
        for i, (point, year) in enumerate(zip(points, years, strict=True)):
            key = hash((self.seed, round(point.x, 6), round(point.y, 6), int(year)))
            data[i] = np.random.default_rng(abs(key)).standard_normal(self.dim)
        return xr.DataArray(
            data,
            dims=("pixel", "band"),
            coords={
                "sample": ("pixel", np.arange(len(locations))),
                "x": ("pixel", points.x.to_numpy()),
                "y": ("pixel", points.y.to_numpy()),
                "year": ("pixel", years),
                "band": np.arange(self.dim),
            },
            name=self.name,
            attrs={"missing_pixels": np.zeros(len(locations), dtype=np.int64)},
        )
