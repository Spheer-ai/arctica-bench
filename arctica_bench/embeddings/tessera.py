from typing import Any

from arctica_bench.embeddings.geozarr import UTMZoneEmbeddingDataset

TESSERA_URL = "s3://us-west-2.opendata.source.coop/tessera/tessera/zarr/v1"


class TesseraEmbeddingDataset(UTMZoneEmbeddingDataset):
    """TESSERA v1.0 embeddings: annual 10 m, 128-d, 2017–2025, read from Zarr on source.coop.

    The default store is the v1.0 (`vultr`) run as published by geotessera: its values are
    identical to the v1.0 NPY tiles that `geotessera download` serves, snapped onto one grid per
    zone. The store's root group holds the `geoemb:` attributes and one GeoZarr group per 6° UTM
    zone (`utm01`…`utm60`), each on its own UTM grid, read as described in
    `UTMZoneEmbeddingDataset`. The int8 embeddings are dequantized with a per-pixel float32
    scale, and a non-finite scale marks a pixel without an embedding.

    v1.1 (`v1.1-dclimate`) has the same layout but masks pixels with few Sentinel-2
    observations, which leaves much of 2017 empty, and lives in a different embedding space.
    """

    name = "tessera_v1"

    def __init__(
        self,
        store: str = TESSERA_URL,
        storage_options: dict[str, Any] | None = None,
        max_workers: int = 64,
    ) -> None:
        super().__init__(store, storage_options=storage_options, max_workers=max_workers)
