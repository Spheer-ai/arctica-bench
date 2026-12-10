from typing import Any

from arctica_bench.embeddings.geozarr import UTMZoneEmbeddingDataset

OLMOEARTH_URL = (
    "s3://us-west-2.opendata.source.coop/olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr"
)


class OlmoEarthEmbeddingDataset(UTMZoneEmbeddingDataset):
    """OlmoEarth v1.3 embeddings: annual 10 m, 128-d, 2017–2025, read from Zarr on source.coop.

    The default store is Ai2's global release (OlmoEarth Artifact License): one GeoZarr group
    per 6° UTM zone (`utm01`…`utm60`), each on its own UTM grid, read as described in
    `UTMZoneEmbeddingDataset`. The int8 embeddings are dequantized as `signed_power` with power
    2 (the same formula as AlphaEarth's `signed_square`), and -128 marks a pixel without an
    embedding: no Sentinel-2 imagery that year, or outside the coverage (Antarctica, open sea,
    and a strip along the 180° meridian).

    The embeddings are Matryoshka: their first 64 bands form a 64-d embedding of their own,
    which `OlmoEarth64EmbeddingDataset` reads.
    """

    name = "olmoearth_v1_3"
    # Keep only this many leading bands (a Matryoshka prefix); None keeps all 128.
    matryoshka_dim: int | None = None

    # Fewer read threads than TESSERA's 64: the store's inner chunks (64 bands x 256 x 256 int8)
    # decode to 4 MB each, so a thread holds ~50-100 MB while it reads a shard's pixels. With 64
    # threads, 2 % of PASTIS (24 k points) took over 4 GB of memory; 16 threads take ~2 GB and
    # read ~1.5x slower.
    def __init__(
        self,
        store: str = OLMOEARTH_URL,
        storage_options: dict[str, Any] | None = None,
        max_workers: int = 16,
    ) -> None:
        super().__init__(
            store,
            storage_options=storage_options,
            max_workers=max_workers,
            dim=self.matryoshka_dim,
        )


class OlmoEarth64EmbeddingDataset(OlmoEarthEmbeddingDataset):
    """OlmoEarth v1.3 64-d embeddings: the first 64 bands of the 128-d ones.

    The store keeps bands 0–63 in inner chunks of their own, so this reads half the data of
    `OlmoEarthEmbeddingDataset`.
    """

    name = "olmoearth_v1_3_64d"
    matryoshka_dim = 64
