import json
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import xarray as xr
from affine import Affine
from huggingface_hub import snapshot_download
from jaxtyping import Float, Int, Shaped
from sklearn.metrics import accuracy_score, f1_score, jaccard_score

from arctica_bench.benchmarks.base import PointBenchmark, Split
from arctica_bench.schemas import Metric, SampleLabels, Samples

REPO_ID = "allenai/planteur-benchmark"
# Pinned, so a changed upstream release can't silently change the benchmark.
REVISION = "51b74a91424e7dc9ea1fe0042390353658af8185"

# Only the patch metadata, the splits and the georeferenced semantic labels are needed: we
# evaluate precomputed embeddings, not the ~258 GB of time series and embeddings.
FILES = ["metadata.geojson", "splits/loio.json", "ANNOTATIONS_GEOTIFF/TARGET_*.tif"]

CLASSES = (
    "background",
    "meadow",
    "fruits, vegetables, flowers",
    "orchard",
    "sugarcane",
    "banana",
    "pineapple",
    "tropical tuber",
)
VOID = 255  # unannotated, or a crop outside the taxonomy: never drawn as a sample

# The leave-one-island-out folds, by `held_out` value -> `Island` in the metadata.
# Saint-Martin (6 patches) is never held out: it is in train in every fold.
ISLANDS: Mapping[str, str] = {
    "guadeloupe": "Guadeloupe",
    "martinique": "Martinique",
    "guyane": "Guyane",
    "reunion": "Réunion",
    "mayotte": "Mayotte",
}

# Label pixels drawn as samples, and train samples a head trains on, as for PASTIS: ~0.8 M of
# the 5 M points are in the official test split, and 0.25-1.5 M in a held-out island's.
N_POINTS = 5_000_000
MAX_TRAIN_SAMPLES = 200_000

# Scored over all 8 classes, as in the paper: a class absent from both the labels and the
# predictions (e.g. a crop that doesn't grow on a held-out island) counts as IoU 0. Passed as a
# dict because sklearn's stubs type `zero_division` as `str` only, though 0 is documented.
_ALL_CLASSES: dict[str, Any] = {
    "labels": list(range(len(CLASSES))),
    "average": "macro",
    "zero_division": 0,
}


def download_planteur(root: Path) -> None:
    """Download the PLANTEUR metadata, splits and semantic labels (~25 MB) into `root`.

    Files already there are skipped. `huggingface_hub` publishes each file atomically and
    locks it while downloading, so concurrent calls on a shared `root` are safe.
    """
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        REPO_ID, repo_type="dataset", revision=REVISION, allow_patterns=FILES, local_dir=root
    )


class PLANTEUR(PointBenchmark):
    """PLANTEUR crop-type semantic segmentation (Ai2, 2026), French overseas territories.

    2,750 patches of 128 x 128 pixels at 10 m in Guadeloupe, Martinique, Guyane, Réunion,
    Mayotte and Saint-Martin, each with a per-pixel map of 8 classes: background and 7 crop
    types, from the 2019 French Land Parcel Identification System. Every sample's year is 2019.
    Labels index `classes`.

    As for PASTIS, the samples are not the patches but `n_points` of their ~45 M labelled
    pixels, drawn once at random with `seed`: each sample is the centre of one label pixel, as
    a point, labelled with that pixel's class. An embedding dataset returns the embedding pixel
    that centre falls in. Void pixels are never drawn, as the paper leaves them out of its
    scores. Each patch's grid is that of its label GeoTIFF (10 m UTM, in one of five zones);
    the points are given in EPSG:4326.

    With `held_out=None` (the default) the split is the official spatial-block one, by patch:
    1,896 train, 411 validation and 443 test patches. With `held_out` one of `ISLANDS`, it is
    that island's leave-one-island-out fold from `splits/loio.json`: test on all of its patches,
    train on the other territories. The paper averages the five folds' mIoU; here each is a
    benchmark of its own. A point takes the split of its patch. The draw doesn't depend on the
    split, so all six benchmarks have the same points and share the name `planteur`, and with
    it one cache entry, as PASTIS's folds do. `run()` neither trains on nor scores the
    validation patches (the paper uses them only to pick the probe's learning rate), and trains
    on at most `max_train_samples` train points. Data licence: ODC-BY.
    """

    name = "planteur"
    classes = CLASSES
    metrics: Mapping[str, Metric] = {
        "accuracy": accuracy_score,
        "miou": partial(jaccard_score, **_ALL_CLASSES),
        "f1_macro": partial(f1_score, **_ALL_CLASSES),
    }
    max_train_samples = MAX_TRAIN_SAMPLES

    def __init__(
        self,
        root: str | Path,
        download: bool = False,
        held_out: str | None = None,
        n_points: int = N_POINTS,
        seed: int = 42,
    ) -> None:
        if held_out is not None and held_out not in ISLANDS:
            raise ValueError(f"held_out must be None or one of {sorted(ISLANDS)}, got {held_out}")
        self.root = Path(root) / "planteur"
        self.held_out = held_out
        if download:
            download_planteur(self.root)

        meta = gpd.read_file(self.root / "metadata.geojson")
        meta = meta.sort_values("ID_PATCH", ignore_index=True)
        patches = meta["ID_PATCH"].to_numpy(dtype=np.int64)
        crs, transforms, targets = [], [], []
        for p in patches:
            with rasterio.open(self.root / "ANNOTATIONS_GEOTIFF" / f"TARGET_{p}.tif") as src:
                crs.append(src.crs.to_string())
                transforms.append(src.transform)
                targets.append(src.read(1))
        stacked = np.stack(targets)
        patch, row, col = _draw_pixels(stacked, n_points, seed)
        label = stacked[patch, row, col].astype(np.int64)

        # Each pixel centre in its patch's UTM zone, then all in EPSG:4326.
        xs, ys = _centres(transforms, patch, row, col)
        zone = np.array(crs)[patch]
        for c in set(crs):  # plain `str`: pyproj misreads numpy strings ("EPSG:EPSG:...")
            m = zone == c
            utm = gpd.GeoSeries(gpd.points_from_xy(xs[m], ys[m]), crs=c)
            xs[m], ys[m] = utm.to_crs(meta.crs).get_coordinates().to_numpy().T

        split = self._patch_splits(meta["split"].to_numpy(), patches)[patch]
        self._samples = gpd.GeoDataFrame(
            {
                "patch": patches[patch],
                "island": meta["Island"].to_numpy()[patch],
                "year": np.full(len(patch), 2019),
                "split": split,
            },
            geometry=gpd.points_from_xy(xs, ys),
            crs=meta.crs,
        )
        self._labels = xr.DataArray(
            label, dims="sample", coords={"sample": np.arange(len(label))}, name="label"
        )

    def _patch_splits(
        self, official: Shaped[np.ndarray, " patch"], patches: Int[np.ndarray, " patch"]
    ) -> Shaped[np.ndarray, " patch"]:
        """The `Split` of each patch: the official one, or the held-out island's fold."""
        if self.held_out is None:
            return np.array([Split(s) for s in official], dtype=object)
        fold = json.loads((self.root / "splits" / "loio.json").read_text())["folds"]
        fold = fold[ISLANDS[self.held_out]]
        split = np.empty(len(patches), dtype=object)
        for s in (Split.TRAIN, Split.VAL, Split.TEST):
            split[np.isin(patches, fold[s])] = s
        if any(s is None for s in split):
            raise ValueError(f"loio.json leaves patches of {self.held_out} without a split")
        return split

    def samples(self) -> Samples:
        return self._samples

    def labels(self) -> SampleLabels:
        return self._labels


def _draw_pixels(
    targets: Shaped[np.ndarray, "patch y x"], n: int, seed: int
) -> tuple[Int[np.ndarray, " point"], Int[np.ndarray, " point"], Int[np.ndarray, " point"]]:
    """`n` random non-void pixels of `targets` (all if fewer), sorted: patch, row and column."""
    labelled = np.flatnonzero(targets.ravel() != VOID)
    if n < len(labelled):
        labelled = np.sort(np.random.default_rng(seed).choice(labelled, n, replace=False))
    patch, row, col = np.unravel_index(labelled, targets.shape)
    return patch.astype(np.int64), row.astype(np.int64), col.astype(np.int64)


def _centres(
    transforms: list[Affine],
    patch: Int[np.ndarray, " point"],
    row: Int[np.ndarray, " point"],
    col: Int[np.ndarray, " point"],
) -> tuple[Float[np.ndarray, " point"], Float[np.ndarray, " point"]]:
    """The centres of the pixels (`row`, `col`) of the grids of `patch`, in their CRS."""
    a, c, e, f = (np.array([getattr(t, k) for t in transforms])[patch] for k in "acef")
    return c + a * (col + 0.5), f + e * (row + 0.5)
