from arctica_bench.embeddings.alphaearth import AEF_MOSAIC_URL, AlphaEarthEmbeddingDataset
from arctica_bench.embeddings.base import EmbeddingDataset
from arctica_bench.embeddings.geozarr import GeoZarrEmbeddingDataset, UTMZoneEmbeddingDataset
from arctica_bench.embeddings.mock import MockEmbeddingDataset
from arctica_bench.embeddings.olmoearth import (
    OLMOEARTH_URL,
    OlmoEarth64EmbeddingDataset,
    OlmoEarthEmbeddingDataset,
)
from arctica_bench.embeddings.spheer import SPHEER_FM_REPO, SpheerFMEmbeddingDataset
from arctica_bench.embeddings.stac import StacCOGEmbeddingDataset
from arctica_bench.embeddings.tessera import TESSERA_URL, TesseraEmbeddingDataset

__all__ = [
    "AEF_MOSAIC_URL",
    "AlphaEarthEmbeddingDataset",
    "EmbeddingDataset",
    "GeoZarrEmbeddingDataset",
    "MockEmbeddingDataset",
    "OLMOEARTH_URL",
    "OlmoEarth64EmbeddingDataset",
    "OlmoEarthEmbeddingDataset",
    "SPHEER_FM_REPO",
    "SpheerFMEmbeddingDataset",
    "StacCOGEmbeddingDataset",
    "TESSERA_URL",
    "TesseraEmbeddingDataset",
    "UTMZoneEmbeddingDataset",
]
