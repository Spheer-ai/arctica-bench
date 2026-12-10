from collections.abc import Sequence
from pathlib import Path
from urllib.parse import quote

from huggingface_hub import hf_hub_download

from arctica_bench.embeddings.huggingface import check_access, gdal_env
from arctica_bench.embeddings.stac import StacCOGEmbeddingDataset

SPHEER_FM_REPO = "spheer/spheer-fm-embeddings"
_HF = f"https://huggingface.co/datasets/{SPHEER_FM_REPO}"
_CATALOG = "albatross-EU-v2025/stac_catalog/catalog.parquet"
# The catalog's asset hrefs are relative to its folder, e.g. `../nl-tiles/31UES/2017.tif`.

# The collections read by default; None reads every collection.
COLLECTIONS: Sequence[str] | None = None


class SpheerFMEmbeddingDataset(StacCOGEmbeddingDataset):
    """SpheerFM (Albatross) embeddings: annual 10 m, 2017–2020, Europe, from Hugging Face.

    Spheer FM is a self-supervised foundation model trained on European Sentinel-2 time
    series. Its embeddings are published as float32 COGs (NaN where there is no embedding) in
    the gated dataset `spheer/spheer-fm-embeddings`, indexed by a STAC catalog, in three
    collections: `nl-tiles` (the Netherlands), `treesat-cogs` (the TreeSatAI area) and
    `pastis-tiles` (the PASTIS tiles). All are read unless `collections` names some.

    Access: accept the terms on https://huggingface.co/datasets/spheer/spheer-fm-embeddings
    (approved at once), then log in with `hf auth login` or set `HF_TOKEN`. Without access
    this raises a `PermissionError` saying so. `revision` is a branch, tag or commit of the
    dataset. Pass `root`, a local copy made with `hf download`, to read from disk instead.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        revision: str = "main",
        collections: Sequence[str] | None = COLLECTIONS,
        max_workers: int = 16,
    ) -> None:
        if root is None:
            check_access(SPHEER_FM_REPO)
            catalog = hf_hub_download(
                SPHEER_FM_REPO, _CATALOG, repo_type="dataset", revision=revision
            )
            # The revision is one path segment: a PR ref such as `refs/pr/2` must be encoded.
            rev = quote(revision, safe="")
            # The hrefs resolve against where the catalog lives on Hugging Face, not against
            # the downloaded copy, so they point at the files of the same revision.
            catalog_href = f"{_HF}/resolve/{rev}/{_CATALOG}"
            env = gdal_env()
        else:
            # A local copy: the hrefs resolve against the catalog's own folder.
            catalog, catalog_href, env = Path(root) / _CATALOG, None, None
        super().__init__(
            catalog,
            name="SpheerFM",
            collections=collections,
            catalog_href=catalog_href,
            gdal_env=env,
            max_workers=max_workers,
        )
