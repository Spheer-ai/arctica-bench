import hashlib
import io
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from arctica_bench.benchmarks import (
    AEF_EVALS,
    EthiopiaCrops,
    LCMAPLandCover,
    LUCASLandUse,
    Split,
    _download,
    aef_evals,
)
from arctica_bench.benchmarks.aef_evals import _AEFEval
from arctica_bench.embeddings import MockEmbeddingDataset
from arctica_bench.heads import MockHead
from arctica_bench.run import run


def _ms(*date: int) -> int:
    return int(datetime(*date, tzinfo=UTC).timestamp() * 1000)


# (label_name, valid start, valid end, split), in the published CSV format.
ROWS = [
    ("water", _ms(2017, 1, 1), _ms(2018, 1, 1), "train"),
    ("trees", _ms(2018, 1, 1), _ms(2019, 1, 1), "train"),
    ("water", _ms(2019, 7, 4), _ms(2019, 7, 4), "test"),
    ("trees", _ms(2020, 10, 1), _ms(2021, 10, 1), "test"),
    ("trees", _ms(2021, 2, 1), _ms(2021, 2, 1), "test"),
]
CLASSES = ["water", "trees"]


def _csv(rows: list[tuple[str, int, int, str]]) -> str:
    return pd.DataFrame(
        {
            "x": [5.0 + i / 100 for i in range(len(rows))],
            "y": 52.0,
            "label": [CLASSES.index(name) for name, *_ in rows],
            "label_name": [name for name, *_ in rows],
            "valid_time_start_ms": [start for _, start, _, _ in rows],
            "valid_time_end_ms": [end for _, _, end, _ in rows],
            "support_time_start_ms": 0,
            "support_time_end_ms": 0,
            "split": [split for *_, split in rows],
        }
    ).to_csv(index=False)


def _zip(csvs: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for path, content in csvs.items():
            z.writestr(f"evaluation/{path}", content)
    return buf.getvalue()


@pytest.fixture
def archive() -> bytes:
    return _zip({cls.path: _csv(ROWS) for cls in AEF_EVALS})


@pytest.fixture
def fake_zenodo(monkeypatch: pytest.MonkeyPatch, archive: bytes) -> list[str]:
    """Serve `archive` instead of Zenodo and record the URLs fetched."""
    fetched: list[str] = []

    def urlopen(url: str) -> io.BytesIO:
        fetched.append(url)
        return io.BytesIO(archive)

    monkeypatch.setattr(_download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(aef_evals, "MD5", hashlib.md5(archive).hexdigest())
    return fetched


def test_samples(tmp_path: Path, fake_zenodo: list[str]):
    bench = LCMAPLandCover(tmp_path, download=True)
    samples = bench.samples()

    assert samples.crs == "EPSG:4326"
    assert (samples.geom_type == "Point").all()
    assert samples.geometry.x.iloc[1] == pytest.approx(5.01)
    assert list(samples["year"]) == [2017, 2018, 2019, 2020, 2021]
    assert list(samples["split"]) == [Split.TRAIN] * 2 + [Split.TEST] * 3
    assert samples["valid_time_start"].iloc[2] == pd.Timestamp(2019, 7, 4)
    assert list(bench.classes) == CLASSES
    labels = bench.labels()
    assert labels.dims == ("sample",)
    assert list(bench.classes[labels.values]) == [name for name, *_ in ROWS]


def test_lucas_land_use_takes_the_middle_of_its_window(tmp_path: Path, fake_zenodo: list[str]):
    years = LUCASLandUse(tmp_path, download=True).samples()["year"]
    assert list(years) == [2017, 2018, 2019, 2021, 2021]


def test_ethiopia_crops_are_all_2020(tmp_path: Path, fake_zenodo: list[str]):
    assert set(EthiopiaCrops(tmp_path, download=True).samples()["year"]) == {2020}


@pytest.mark.parametrize("cls", AEF_EVALS, ids=lambda cls: cls.name)
def test_run_end_to_end(tmp_path: Path, fake_zenodo: list[str], cls: type[_AEFEval]):
    metrics = run(MockEmbeddingDataset(), cls(tmp_path, download=True), MockHead())
    assert set(metrics) == {"balanced_accuracy", "accuracy", "f1_macro"}


def test_download_skips_existing(tmp_path: Path, fake_zenodo: list[str]):
    for cls in AEF_EVALS:
        cls(tmp_path, download=True)
    assert fake_zenodo == [aef_evals.ZENODO_URL]


def test_rejects_labels_not_matching_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    csv = _csv(ROWS).replace(",1,trees,", ",2,trees,")  # label 1 skipped
    archive = _zip({LCMAPLandCover.path: csv})
    monkeypatch.setattr(_download.urllib.request, "urlopen", lambda url: io.BytesIO(archive))
    monkeypatch.setattr(aef_evals, "MD5", hashlib.md5(archive).hexdigest())
    with pytest.raises(ValueError, match="one-to-one"):
        LCMAPLandCover(tmp_path, download=True)
