from collections.abc import Mapping
from functools import partial
from pathlib import Path

import geopandas as gpd
import numpy as np
import xarray as xr
from sklearn.metrics import accuracy_score, f1_score

from arctica_bench.benchmarks._download import extract, fetch
from arctica_bench.benchmarks.base import PointBenchmark, Split
from arctica_bench.schemas import Metric, SampleLabels, Samples

ZENODO_URL = "https://zenodo.org/records/6780578/files/{}?download=1"

# Only the sample metadata is needed: we evaluate precomputed embeddings, not the imagery.
FILES = {"geojson.zip": "aa749718f3cb76c1dfc9cddc2ed201db"}


def download_treesatai(root: Path) -> None:
    """Download and extract the TreeSatAI sample metadata (~8 MB) into `root` if missing.

    Safe to call concurrently on a shared `root`: each call works in private temporary files
    and publishes every finished file with an atomic `os.replace`.
    """
    root.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        fetch(ZENODO_URL.format(name), root / name, md5)
        extract(root / name, root)


class _TreeSatAI(PointBenchmark):
    """TreeSatAI tree classification (Ahlswede et al., ESSD 2023), Lower Saxony.

    Each sample is the centre point of a 60 m x 60 m patch, labelled with the sampled stand's
    class at this benchmark's `level`; labels index into the sorted `classes`. The official
    90/10 train/test split is used as is.

    Years before `min_year` (2017 by default) are snapped up to it, because many embedding
    datasets start in 2017. Pass `min_year=None` to keep the original 2011-2020 years.
    """

    level: str
    metrics: Mapping[str, Metric] = {
        "accuracy": accuracy_score,
        "f1_macro": partial(f1_score, average="macro"),
        "f1_weighted": partial(f1_score, average="weighted"),
    }

    def __init__(
        self,
        root: str | Path,
        download: bool = False,
        min_year: int | None = 2017,
    ) -> None:
        self.root = Path(root) / "treesatai"
        if download:
            download_treesatai(self.root)

        points = gpd.read_file(self.root / "geojson" / "p.GeoJSON")
        points = points.sort_values("IMG_ID", ignore_index=True)

        year = points["YEAR"].astype(int)
        if min_year is not None:
            year = year.clip(lower=min_year)

        split = np.array([Split(s) for s in points["SPLIT"]], dtype=object)

        self._samples = gpd.GeoDataFrame(
            {
                "filename": points["IMG_ID"] + ".tif",
                "year": year,
                "split": split,
                self.level: points[self.level],
            },
            geometry=points.geometry,
            crs=points.crs,
        )
        self.classes, labels = np.unique(self._samples[self.level], return_inverse=True)
        self._labels = xr.DataArray(
            labels.astype(np.int64),
            dims="sample",
            coords={"sample": np.arange(len(labels))},
            name="label",
        )

    def samples(self) -> Samples:
        return self._samples

    def labels(self) -> SampleLabels:
        return self._labels


class TreeSatAIL1(_TreeSatAI):
    """TreeSatAI leaf type: broadleaf, needleleaf or cleared (3 classes)."""

    name = "treesatai_l1"
    level = "l1"


class TreeSatAIL2(_TreeSatAI):
    """TreeSatAI tree group, e.g. beech, oak, spruce (10 classes)."""

    name = "treesatai_l2"
    level = "l2"


class TreeSatAIL3(_TreeSatAI):
    """TreeSatAI tree species, e.g. european beech, sessile oak (20 classes)."""

    name = "treesatai_l3"
    level = "l3"
