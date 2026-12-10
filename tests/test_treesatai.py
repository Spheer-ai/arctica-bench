import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point

from arctica_bench.benchmarks import (
    Split,
    TreeSatAIL1,
    TreeSatAIL2,
    TreeSatAIL3,
    _download,
    treesatai,
)
from arctica_bench.benchmarks.treesatai import _TreeSatAI
from arctica_bench.embeddings import MockEmbeddingDataset
from arctica_bench.heads import MockHead
from arctica_bench.run import run

PATCHES = {
    "Abies_alba_3_834_WEFL_NLF": (2018, "train"),
    "Fagus_sylvatica_7_1_BI_NLF": (2011, "train"),
    "Picea_abies_2_5_BI_NLF": (2020, "test"),
    "Tilia_spec_4_9_BI_NLF": (2016, "train"),
}
LEVELS = {
    "l1": ["needleleaf", "broadleaf", "needleleaf", "broadleaf"],
    "l2": ["fir", "beech", "spruce", "long-lived deciduous"],
    "l3": ["silver fir", "european beech", "norway spruce", "linden"],
}


def _zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buf.getvalue()


@pytest.fixture
def zips() -> dict[str, bytes]:
    points = gpd.GeoDataFrame(
        {
            "IMG_ID": list(PATCHES),
            "YEAR": [str(year) for year, _ in PATCHES.values()],
            "SPLIT": [split for _, split in PATCHES.values()],
            **LEVELS,
        },
        geometry=[Point(500_000 + 100 * i, 5_800_000) for i in range(len(PATCHES))],
        crs="EPSG:25832",
    )
    return {"geojson.zip": _zip({"geojson/p.GeoJSON": points.to_json()})}


@pytest.fixture
def fake_zenodo(monkeypatch: pytest.MonkeyPatch, zips: dict[str, bytes]) -> list[str]:
    """Serve `zips` instead of Zenodo and record which files were fetched."""
    fetched: list[str] = []

    def urlopen(url: str) -> io.BytesIO:
        name = url.split("/")[-1].split("?")[0]
        fetched.append(name)
        return io.BytesIO(zips[name])

    monkeypatch.setattr(_download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(
        treesatai, "FILES", {n: hashlib.md5(b).hexdigest() for n, b in zips.items()}
    )
    return fetched


BENCHMARKS = [TreeSatAIL1, TreeSatAIL2, TreeSatAIL3]


def test_samples(tmp_path: Path, fake_zenodo: list[str]):
    samples = TreeSatAIL3(tmp_path, download=True).samples()

    assert list(samples.columns) == ["filename", "year", "split", "l3", "geometry"]
    assert samples.crs == "EPSG:25832"
    assert (samples.geom_type == "Point").all()
    assert list(samples["filename"]) == sorted(f"{name}.tif" for name in PATCHES)
    assert list(samples["year"]) == [2018, 2017, 2020, 2017]
    assert list(samples["split"]).count(Split.TEST) == 1
    assert list(samples["split"]).count(Split.TRAIN) == 3
    assert samples.loc[samples["l3"] == "norway spruce", "split"].item() == Split.TEST


@pytest.mark.parametrize("cls", BENCHMARKS)
def test_labels_follow_level(tmp_path: Path, fake_zenodo: list[str], cls: type[_TreeSatAI]):
    bench = cls(tmp_path, download=True)
    assert bench.name == f"treesatai_{cls.level}"
    assert list(bench.classes) == sorted(set(LEVELS[cls.level]))
    labels = bench.labels()
    assert labels.dims == ("sample",)
    assert list(bench.classes[labels.values]) == LEVELS[cls.level]


def test_download_skips_existing(tmp_path: Path, fake_zenodo: list[str]):
    for cls in BENCHMARKS:
        cls(tmp_path, download=True)
    assert fake_zenodo == ["geojson.zip"]


def test_download_rejects_bad_checksum(
    tmp_path: Path, fake_zenodo: list[str], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(treesatai.FILES, "geojson.zip", "0" * 32)
    with pytest.raises(OSError, match="MD5 mismatch"):
        TreeSatAIL1(tmp_path, download=True)
    assert not (tmp_path / "treesatai" / "geojson.zip").exists()
    assert not list((tmp_path / "treesatai").glob("*.part"))


def test_concurrent_downloads(tmp_path: Path, fake_zenodo: list[str]):
    root = tmp_path / "treesatai"
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: treesatai.download_treesatai(root), range(8)))
    assert (root / "geojson" / "p.GeoJSON").exists()
    assert not list(root.glob("*.part"))
    assert len(TreeSatAIL1(tmp_path).samples()) == len(PATCHES)


@pytest.mark.parametrize("cls", BENCHMARKS)
def test_run_end_to_end(tmp_path: Path, fake_zenodo: list[str], cls: type[_TreeSatAI]):
    metrics = run(MockEmbeddingDataset(), cls(tmp_path, download=True), MockHead())
    assert set(metrics) == {"accuracy", "f1_macro", "f1_weighted"}


def test_min_year(tmp_path: Path, fake_zenodo: list[str]):
    raw = TreeSatAIL1(tmp_path, download=True, min_year=None).samples()
    assert list(raw["year"]) == [2018, 2011, 2020, 2016]
    snapped = TreeSatAIL1(tmp_path, min_year=2019).samples()
    assert list(snapped["year"]) == [2019, 2019, 2020, 2019]
