from abc import ABC, abstractmethod
from collections.abc import Iterable

from arctica_bench.schemas import Locations, Pixels


class EmbeddingDataset(ABC):
    """A source of precomputed, dense per-pixel embeddings (GeoZarr, folder of COGs, ...).

    The dataset knows nothing about benchmarks. Its core job is `subset`: extracting the
    embeddings of the pixels covered by a set of locations, reading only the data that intersects
    them. CRS and embedding dimension are implementation details: a folder of COGs may well mix
    several CRSs, so each implementation reprojects the locations itself.
    """

    name: str

    @property
    @abstractmethod
    def years(self) -> list[int]:
        """Years for which embeddings are available."""

    @abstractmethod
    def subset(self, locations: Locations) -> Pixels:
        """Return the embeddings of the valid pixels covered by each location.

        `locations` has a `geometry` column, a `year` column and a CRS. Points select the pixel
        they fall in; polygons select the pixels whose centre lies inside them.

        The result is in long format with dims `("pixel", "band")`, and coords on `pixel`:
        `sample` (positional index of the row in `locations`), `x` and `y` (pixel centre in the
        source CRS) and `year`.

        Pixels without a valid (finite) embedding, and those of a location lying beyond the
        dataset, are left out, so a location may come back with fewer pixels or none. Their
        count per location goes in `attrs["missing_pixels"]`: an int array aligned with the
        rows of `locations`. `run` reports them in a `MissingEmbeddingsWarning`.
        """


def validate_locations(locations: Locations, years: Iterable[int]) -> None:
    """Raise if `locations` lacks a CRS or a `year` column, or asks for an unavailable year."""
    if locations.crs is None:
        raise ValueError("locations must have a CRS")
    if "year" not in locations.columns:
        raise ValueError("locations must have a 'year' column")
    missing = set(locations["year"].astype(int)) - set(years)
    if missing:
        raise ValueError(f"years {sorted(missing)} not available, have {sorted(years)}")
