from typing import Any

from arctica_bench.embeddings.geozarr import GeoZarrEmbeddingDataset

AEF_MOSAIC_URL = "s3://us-west-2.opendata.source.coop/tge-labs/aef-mosaic"


class AlphaEarthEmbeddingDataset(GeoZarrEmbeddingDataset):
    """AlphaEarth Foundations embeddings: annual 10 m, 64-d, 2017–2025, read from source.coop.

    The default store is the Google Satellite Embedding V1 mosaic on source.coop: a single
    GeoZarr group on one global grid, with int8 values dequantized as `signed_square` and -128
    marking a pixel without an embedding.
    """

    def __init__(
        self,
        store: str = AEF_MOSAIC_URL,
        storage_options: dict[str, Any] | None = None,
        max_workers: int = 64,
    ) -> None:
        super().__init__(
            store, name="alphaearth", storage_options=storage_options, max_workers=max_workers
        )
