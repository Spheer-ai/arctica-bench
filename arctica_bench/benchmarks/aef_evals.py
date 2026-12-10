"""The AlphaEarth Foundations evaluation suite (Brown et al., 2025), as point benchmarks.

Google DeepMind published the 15 evaluations of the AlphaEarth Foundations paper as
"Supplemental Evaluation Datasets" on Zenodo (doi:10.5281/zenodo.16585402): one CSV of labelled
points per evaluation, with a fixed train/test split and the time window each label is valid
for. The 11 classification evaluations whose labels fit a single annual embedding are
implemented here. The two change detection evaluations (`lcmap_lcc`, `lcmap_luc`) need a pair
of years per sample, and the two regression evaluations (`aster_ged`, `openet_ensemble`) need
regression heads; docs/alphaearth-evals.md says why each is left out.

Each sample gets the calendar year its label is valid for (see `_AEFEval._year`), since the
embedding datasets publish one embedding per calendar year.
"""

from collections.abc import Mapping
from functools import partial
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from arctica_bench.benchmarks._download import extract, fetch
from arctica_bench.benchmarks.base import PointBenchmark, Split
from arctica_bench.schemas import Metric, SampleLabels, Samples

ZENODO_URL = "https://zenodo.org/records/16585402/files/evaluation.zip?download=1"
MD5 = "dabf937b8b404ce399afc19fb041dcc4"


def download_aef_evals(root: Path) -> None:
    """Download and extract the evaluation suite (~21 MB zipped, ~95 MB of CSVs) into `root`.

    Skips the download if the archive is already there. Safe to call concurrently on a shared
    `root`, like `download_treesatai`.
    """
    root.mkdir(parents=True, exist_ok=True)
    fetch(ZENODO_URL, root / "evaluation.zip", MD5)
    extract(root / "evaluation.zip", root)


class _AEFEval(PointBenchmark):
    """One classification evaluation of the AlphaEarth suite.

    Each sample is a point (EPSG:4326) with one class; labels index into `classes`. The
    published train/test split is used as is. The paper instead trains on repeated balanced
    draws from the train split (1, 10 and up to 300 samples per class) and reports balanced
    accuracy, which is reported here too (with accuracy and macro F1).
    """

    # The CSV, relative to the extracted `evaluation/` directory.
    path: str
    metrics: Mapping[str, Metric] = {
        "balanced_accuracy": balanced_accuracy_score,
        "accuracy": accuracy_score,
        "f1_macro": partial(f1_score, average="macro"),
    }

    def __init__(self, root: str | Path, download: bool = False) -> None:
        self.root = Path(root) / "aef_evals"
        if download:
            download_aef_evals(self.root)

        table = pd.read_csv(self.root / "evaluation" / self.path)
        start = pd.to_datetime(table["valid_time_start_ms"], unit="ms")
        end = pd.to_datetime(table["valid_time_end_ms"], unit="ms")

        # `label` is a dense remapping of `label_name`; recover the names in label order.
        codes, first = np.unique(table["label"].to_numpy(), return_index=True)
        self.classes = table["label_name"].to_numpy()[first]
        pairs = set(zip(table["label"], table["label_name"], strict=True))
        if list(codes) != list(range(len(codes))) or len(pairs) != len(set(self.classes)):
            raise ValueError(f"{self.path}: labels are not a one-to-one map of label names")

        split = np.array([Split(s) for s in table["split"]], dtype=object)
        self._samples = gpd.GeoDataFrame(
            {
                "year": self._year(start, end),
                "split": split,
                "label_name": table["label_name"],
                "valid_time_start": start,
                "valid_time_end": end,
            },
            geometry=gpd.points_from_xy(table["x"], table["y"]),
            crs="EPSG:4326",
        )
        self._labels = xr.DataArray(
            table["label"].to_numpy(np.int64),
            dims="sample",
            coords={"sample": np.arange(len(table))},
            name="label",
        )

    def _year(self, start: pd.Series, end: pd.Series) -> pd.Series:
        """The embedding year of each sample: by default the year its valid window starts.

        That is the labelled calendar year for annual labels, and the observation year for
        single-date ones. Subclasses override this where the window says otherwise.
        """
        return start.dt.year

    def samples(self) -> Samples:
        return self._samples

    def labels(self) -> SampleLabels:
        return self._labels


class LCMAPLandCover(_AEFEval):
    """USGS LCMAP reference land cover, CONUS, 2017-2021 (6 classes, annual labels)."""

    name = "lcmap_lc"
    path = "lcmap/lcmap_lc/lcmap_lc.csv"


class LCMAPLandUse(_AEFEval):
    """USGS LCMAP reference land use, CONUS, 2017-2021 (6 classes, annual labels)."""

    name = "lcmap_lu"
    path = "lcmap/lcmap_lu/lcmap_lu.csv"


class LUCASLandCover(_AEFEval):
    """EU LUCAS 2018 survey land cover, Europe (40 classes, observed on the survey date)."""

    name = "lucas_lc"
    path = "lucas/lucas_lc/lucas_lc.csv"


class LUCASLandUse(_AEFEval):
    """EU LUCAS 2018 survey land use, Europe (15 classes).

    The valid window is the year centred on the survey date, so it starts in 2017 for about 40%
    of the points; the year of its midpoint, the survey year, is used instead of its start.
    """

    name = "lucas_lu"
    path = "lucas/lucas_lu/lucas_lu.csv"

    def _year(self, start: pd.Series, end: pd.Series) -> pd.Series:
        return (start + (end - start) / 2).dt.year


class GLanCE(_AEFEval):
    """GLanCE global land cover training data, 2017-2020 (11 classes, annual labels)."""

    name = "glance"
    path = "glance/glance.csv"


class AfricaCropMask(_AEFEval):
    """Crop / non-crop in Sub-Saharan Africa, 2019-2020 (2 classes, annual labels)."""

    name = "africa_crop_mask"
    path = "africa_crop_mask/africa_crop_mask.csv"


class CanadaCropsFine(_AEFEval):
    """AAFC Annual Crop Inventory ground truth, Canada, 2017-2022 (24 crop and land classes).

    Labels are field observations from June to September.
    """

    name = "canada_crops_fine"
    path = "canada_crops/canada_crops_fine/canada_crops_fine.csv"


class CanadaCropsCoarse(_AEFEval):
    """AAFC Annual Crop Inventory ground truth, Canada, 2017-2022 (9 coarse classes)."""

    name = "canada_crops_coarse"
    path = "canada_crops/canada_crops_coarse/canada_crops_coarse.csv"


class EthiopiaCrops(_AEFEval):
    """EthCT2020 crop types in the 2020/21 Meher season, Ethiopia (4 classes).

    All points were surveyed in the one season, June 2020 to February 2021; the 6% surveyed in
    January or February 2021 still describe the 2020 crop, so every sample gets 2020.
    """

    name = "ethiopia_crops"
    path = "ethiopia_crops/ethiopia_crops.csv"

    def _year(self, start: pd.Series, end: pd.Series) -> pd.Series:
        return pd.Series(2020, index=start.index)


class USTrees(_AEFEval):
    """iNaturalist research-grade tree observations, US, 2017-2022 (39 genera).

    The valid window starts on the observation date. CC-BY-NC, unlike the other evaluations.
    """

    name = "us_trees"
    path = "us_trees/us_trees.csv"


class DescalsOilPalm(_AEFEval):
    """Global oil palm extent (Descals et al.), 2019-2021 (3 classes, annual labels)."""

    name = "descals"
    path = "descals/descals.csv"


AEF_EVALS: tuple[type[_AEFEval], ...] = (
    LCMAPLandCover,
    LCMAPLandUse,
    LUCASLandCover,
    LUCASLandUse,
    GLanCE,
    AfricaCropMask,
    CanadaCropsFine,
    CanadaCropsCoarse,
    EthiopiaCrops,
    USTrees,
    DescalsOilPalm,
)
