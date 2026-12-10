import os
from pathlib import Path

import geopandas as gpd
import httpx2
import numpy as np
import pyproj
import pytest
import rasterio
from affine import Affine
from huggingface_hub import get_token
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from shapely.geometry import Point, box
from stac_catalog import Item, write

from arctica_bench.embeddings import huggingface, spheer
from arctica_bench.embeddings.spheer import SpheerFMEmbeddingDataset

URL = "https://huggingface.co/datasets/spheer/spheer-fm-embeddings"


def _http_error(cls: type[HfHubHTTPError], status: int) -> HfHubHTTPError:
    response = httpx2.Response(status, request=httpx2.Request("GET", URL))
    return cls("denied", response=response)


@pytest.mark.parametrize("token", [None, "hf_token"])
def test_gated_dataset_raises_how_to_get_access(monkeypatch: pytest.MonkeyPatch, token: str | None):
    def deny(*args: object, **kwargs: object) -> None:
        raise _http_error(GatedRepoError, 403)

    monkeypatch.setattr(huggingface, "auth_check", deny)
    monkeypatch.setattr(huggingface, "get_token", lambda: token)
    with pytest.raises(PermissionError, match="request access") as e:
        SpheerFMEmbeddingDataset()
    assert URL in str(e.value)
    assert ("hf auth login" in str(e.value)) == (token is None)


def test_bad_token_raises(monkeypatch: pytest.MonkeyPatch):
    def deny(*args: object, **kwargs: object) -> None:
        raise _http_error(HfHubHTTPError, 401)

    monkeypatch.setattr(huggingface, "auth_check", deny)
    with pytest.raises(PermissionError, match="token"):
        huggingface.check_access("spheer/spheer-fm-embeddings")


def test_gdal_env_carries_token_only_when_there_is_one(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(huggingface, "get_token", lambda: "hf_secret")
    assert huggingface.gdal_env()["GDAL_HTTP_HEADERS"] == "Authorization: Bearer hf_secret"
    monkeypatch.setattr(huggingface, "get_token", lambda: None)
    assert "GDAL_HTTP_HEADERS" not in huggingface.gdal_env()


def _local_copy(tmp_path: Path) -> Path:
    """A local `hf download` copy with one item per collection; returns its catalog."""
    run = tmp_path / "albatross-EU-v2025"
    grid = Affine(10.0, 0.0, 600000.0, 0.0, -10.0, 5800000.0)
    items = [
        Item(f"albatross-EU-v2025/{c}/0/2018.tif", c, 2018, "EPSG:32631", grid, values)
        for c, values in [
            ("treesat-cogs", np.full((3, 16, 16), 1.0, dtype=np.float32)),
            ("nl-tiles", np.full((3, 16, 16), 2.0, dtype=np.float32)),
        ]
    ]
    catalog = write(tmp_path, items)
    (run / "stac_catalog").mkdir(parents=True)
    catalog.rename(run / "stac_catalog" / "catalog.parquet")
    _relative_to_catalog_folder(run / "stac_catalog" / "catalog.parquet")
    return run / "stac_catalog" / "catalog.parquet"


def test_local_copy_reads_every_collection(tmp_path: Path):
    """A local `hf download` copy: the catalog's relative hrefs resolve to the local files."""
    _local_copy(tmp_path)
    dataset = SpheerFMEmbeddingDataset(root=tmp_path)
    assert dataset.name == "SpheerFM"
    assert set(dataset.items["collection"]) == {"treesat-cogs", "nl-tiles"}
    x, y = pyproj.Transformer.from_crs(32631, 4326, always_xy=True).transform(600055, 5799955)
    out = dataset.subset(gpd.GeoDataFrame({"year": [2018]}, geometry=[Point(x, y)], crs=4326))
    np.testing.assert_array_equal(out.values, np.ones((1, 3)))


def test_pr_revision_is_encoded_in_hrefs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Hugging Face serves `refs/pr/2` only as one encoded path segment; raw, it's a 404."""
    catalog = _local_copy(tmp_path)
    monkeypatch.setattr(spheer, "check_access", lambda repo: None)
    monkeypatch.setattr(spheer, "hf_hub_download", lambda *args, **kwargs: str(catalog))
    dataset = SpheerFMEmbeddingDataset(revision="refs/pr/2")
    assert dataset.items["href"].iloc[0] == (
        f"{URL}/resolve/refs%2Fpr%2F2/albatross-EU-v2025/treesat-cogs/0/2018.tif"
    )


def _relative_to_catalog_folder(catalog: Path) -> None:
    """Make the hrefs relative to the catalog's folder (`stac_catalog/`), as in the real one."""
    items = gpd.read_parquet(catalog)
    items["assets"] = [
        {
            "embeddings": {
                **a["embeddings"],
                "href": "../" + a["embeddings"]["href"].removeprefix("albatross-EU-v2025/"),
            }
        }
        for a in items["assets"]
    ]
    items.to_parquet(catalog)


def _has_access() -> bool:
    """Whether network tests are on and the Hugging Face token may read the dataset."""
    if not os.environ.get("ARCTICA_NETWORK_TESTS") or get_token() is None:
        return False
    try:
        huggingface.check_access(spheer.SPHEER_FM_REPO)
    except PermissionError:
        return False
    return True


# Live tests against the gated Hugging Face dataset: need network access and a token of an
# account that accepted the dataset's terms. Without access they are skipped, not failed.
live = pytest.mark.skipif(
    not _has_access(),
    reason="needs ARCTICA_NETWORK_TESTS and a Hugging Face token with access to the dataset",
)


def _direct(dataset: SpheerFMEmbeddingDataset, item: int, row: int, col: int) -> np.ndarray:
    """One pixel read straight from the COG, bypassing the dataset's batching."""
    env = rasterio.Env(**huggingface.gdal_env())  # pyright: ignore[reportArgumentType]
    with env, rasterio.open(dataset.items["href"].iloc[item]) as src:
        return src.read(window=((row, row + 1), (col, col + 1)))[:, 0, 0]


def _probe(dataset: SpheerFMEmbeddingDataset, item: int) -> tuple[int, int, Point, Point]:
    """A pixel near the middle of `item` with an embedding, and a point and polygon there."""
    geobox = dataset._geoboxes[item]
    ny, nx = geobox.shape
    assert geobox.crs is not None
    to_4326 = pyproj.Transformer.from_crs(geobox.crs.to_wkt(), 4326, always_xy=True)
    for row, col in [(ny // 2, nx // 2), (ny // 3, nx // 3), (2 * ny // 3, 2 * nx // 3)]:
        if np.isfinite(_direct(dataset, item, row, col)).all():
            x, y = geobox.affine * (col + 0.5, row + 0.5)
            return row, col, Point(to_4326.transform(x, y)), Point(x, y)
    raise AssertionError(f"no embedding near the middle of item {item}")


@live
@pytest.mark.parametrize("collection", ["treesat-cogs", "nl-tiles", "pastis-tiles"])
def test_live_collection(collection: str):
    dim = 100
    dataset = SpheerFMEmbeddingDataset(collections=[collection])
    assert dataset.dim == dim
    item = int(np.flatnonzero(dataset.items["collection"] == collection)[0])
    year = int(dataset.items["year"].iloc[item])
    row, col, _, native = _probe(dataset, item)
    crs = str(dataset._geoboxes[item].crs)
    # In the item's CRS, so the 50 m square holds exactly 5 x 5 pixel centres.
    square = box(native.x - 25, native.y - 25, native.x + 25, native.y + 25)
    locs = gpd.GeoDataFrame({"year": [year, year]}, geometry=[native, square], crs=crs)
    out = dataset.subset(locs)
    assert out.sizes["band"] == dim
    assert np.isfinite(out.values).all()
    assert set(out["crs"].values) == {crs}
    assert list(np.bincount(out["sample"].values)) == [1, 25]
    assert list(out.attrs["missing_pixels"]) == [0, 0]
    np.testing.assert_allclose(out.values[0], _direct(dataset, item, row, col))


@live
def test_live_pastis_across_utm_zones():
    dataset = SpheerFMEmbeddingDataset(collections=["pastis-tiles"])
    year = 2019
    items = np.flatnonzero(dataset.items["year"] == year)
    probes = [_probe(dataset, int(i)) for i in items]
    locs = gpd.GeoDataFrame(
        {"year": [year] * len(probes)}, geometry=[p[2] for p in probes], crs=4326
    )
    out = dataset.subset(locs)
    assert list(out["sample"]) == list(range(len(items)))
    assert set(out["crs"].values) == {"EPSG:32630", "EPSG:32631", "EPSG:32632"}


@live
def test_live_all_collections_together():
    """By default every collection is read, so they must all share the same dims."""
    dataset = SpheerFMEmbeddingDataset()
    assert set(dataset.items["collection"]) == {"treesat-cogs", "nl-tiles", "pastis-tiles"}
    assert dataset.dim == 100
