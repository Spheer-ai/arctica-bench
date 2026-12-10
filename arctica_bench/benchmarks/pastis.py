import copy
from collections.abc import Mapping
from functools import partial
from pathlib import Path

import geopandas as gpd
import numpy as np
import xarray as xr
from affine import Affine
from jaxtyping import Float, Int, Shaped
from odc.geo.geobox import GeoBox
from sklearn.metrics import accuracy_score, f1_score, jaccard_score

from arctica_bench.benchmarks._download import extract_remote
from arctica_bench.benchmarks.base import PointBenchmark, Split
from arctica_bench.schemas import Metric, SampleLabels, Samples

# Range requests need the plain file URL: Zenodo ignores them with `?download=1`.
ZENODO_URL = "https://zenodo.org/records/5012942/files/PASTIS.zip"

# Only the patch metadata and the semantic labels are needed: we evaluate precomputed
# embeddings, not the Sentinel-2 time series that make up almost all of the 29 GB archive.
_PREFIX = "PASTIS/"


def _wanted(member: str) -> bool:
    name = member.removeprefix(_PREFIX)
    return name == "metadata.geojson" or (
        name.startswith("ANNOTATIONS/TARGET_") and name.endswith(".npy")
    )


def download_pastis(root: Path) -> None:
    """Download the PASTIS metadata and semantic labels into `root` if missing.

    They take ~10 MB to download and ~130 MB on disk, read straight out of the 29 GB Zenodo
    archive with HTTP range requests. Safe to call concurrently on a shared `root`: every file
    is published with an atomic `os.replace`.
    """
    root.mkdir(parents=True, exist_ok=True)
    extract_remote(ZENODO_URL, root, _wanted, strip=_PREFIX)


# The paper's five cross-validation folds (train, val, test), as in `train_semantic.py` of
# https://github.com/VSainteuf/utae-paps.
FOLDS: Mapping[int, tuple[tuple[int, ...], int, int]] = {
    1: ((1, 2, 3), 4, 5),
    2: ((2, 3, 4), 5, 1),
    3: ((3, 4, 5), 1, 2),
    4: ((4, 5, 1), 2, 3),
    5: ((5, 1, 2), 3, 4),
}

CLASSES = (
    "background",
    "meadow",
    "soft winter wheat",
    "corn",
    "winter barley",
    "winter rapeseed",
    "spring barley",
    "sunflower",
    "grapevine",
    "beet",
    "winter triticale",
    "winter durum wheat",
    "fruits, vegetables, flowers",
    "potatoes",
    "leguminous fodder",
    "soybeans",
    "orchard",
    "mixed cereal",
    "sorghum",
)
VOID = 19  # PASTIS's label for unannotated pixels, which are never drawn as samples

PATCH_SIZE = 128
RESOLUTION = 10.0

# Label pixels drawn as samples: every patch is a test patch in one fold, so each fold has
# ~1 M test points. Train points per fold (~3 M) are capped at `MAX_TRAIN_SAMPLES` for training,
# which keeps KNN affordable.
N_POINTS = 5_000_000
MAX_TRAIN_SAMPLES = 200_000


class PASTIS(PointBenchmark):
    """PASTIS crop-type semantic segmentation (Garnot & Landrieu, ICCV 2021), France.

    2,433 patches of 128 x 128 pixels at 10 m in four Sentinel-2 tiles, each with a per-pixel
    map of 19 classes: background and 18 crop types, from the 2019 French Land Parcel
    Identification System. Every sample's year is 2019. Labels index `classes`.

    The samples are not the patches but `n_points` of their ~36 M labelled pixels, drawn once at
    random with `seed` (the same in every fold): each sample is the centre of one label pixel,
    as a point, labelled with that pixel's class. An embedding dataset returns the embedding
    pixel that centre falls in, so a label pixel takes the embedding pixel under its midpoint,
    whatever the dataset's grid. Unannotated (void) pixels are never drawn, as the paper leaves
    them out of its scores. The points are given in the published Lambert-93 (EPSG:2154).

    Each patch lies on the 10 m UTM grid of its Sentinel-2 tile (`_utm_grids`), which is also
    the grid of TESSERA and SpheerFM, so for them each point falls in the centre of its pixel.

    The paper cross-validates over five folds of patches, each time training on three,
    validating on one (`Split.VAL`) and testing on the last. `fold` (1-5) picks one of these
    splits (`FOLDS`); a point takes the split of its patch. Every patch is in the test split of
    exactly one fold, so with the default 5 M points each fold has ~1 M test points. The paper
    pools the test predictions of all five folds (`run_folds`). `run()` neither trains on nor
    scores the validation fold, and trains on at most `max_train_samples` of the ~3 M train
    points. The paper's U-TAE reads the Sentinel-2 time series; here a head reads frozen
    embeddings, which already summarise the year. Data licence: CC-BY 4.0.
    """

    name = "pastis"
    classes = CLASSES
    metrics: Mapping[str, Metric] = {
        "accuracy": accuracy_score,
        "miou": partial(jaccard_score, average="macro"),
        "f1_macro": partial(f1_score, average="macro"),
    }
    max_train_samples = MAX_TRAIN_SAMPLES

    def __init__(
        self,
        root: str | Path,
        download: bool = False,
        fold: int = 1,
        n_points: int = N_POINTS,
        seed: int = 42,
    ) -> None:
        if fold not in FOLDS:
            raise ValueError(f"fold must be one of {sorted(FOLDS)}, got {fold}")
        self.root = Path(root) / "pastis"
        self.fold = fold
        if download:
            download_pastis(self.root)

        meta = gpd.read_file(self.root / "metadata.geojson")
        meta = meta.sort_values("ID_PATCH", ignore_index=True)
        grids = _utm_grids(meta.geometry, meta["TILE"].to_numpy())
        targets = np.stack(
            [
                np.load(self.root / "ANNOTATIONS" / f"TARGET_{patch}.npy")[0]
                for patch in meta["ID_PATCH"].astype(int)
            ]
        )
        patch, row, col = _draw_pixels(targets, n_points, seed)
        label = targets[patch, row, col].astype(np.int64)

        # Each pixel centre in its patch's UTM zone, then all in Lambert-93.
        crs = np.array([str(g.crs) for g in grids])
        xs, ys = np.empty(len(patch)), np.empty(len(patch))
        for zone in np.unique(crs):
            m = crs[patch] == zone
            centres = gpd.points_from_xy(*_centres(grids, patch[m], row[m], col[m]))
            # Plain `str`: pyproj misreads numpy strings ("EPSG:EPSG:...").
            utm = gpd.GeoSeries(centres, crs=str(zone))
            xs[m], ys[m] = utm.to_crs(meta.crs).get_coordinates().to_numpy().T

        fold_of = meta["Fold"].to_numpy(dtype=np.int64)[patch]
        self._samples = gpd.GeoDataFrame(
            {
                "patch": meta["ID_PATCH"].to_numpy(dtype=np.int64)[patch],
                "fold": fold_of,
                "year": np.full(len(patch), 2019),
                "split": _splits(fold_of, fold),
            },
            geometry=gpd.points_from_xy(xs, ys),
            crs=meta.crs,
        )
        self._labels = xr.DataArray(
            label, dims="sample", coords={"sample": np.arange(len(label))}, name="label"
        )

    def folds(self) -> list[PASTIS]:
        """The benchmark of each of the five folds, sharing these points (drawn only once)."""
        out = []
        for fold in FOLDS:
            benchmark = copy.copy(self)
            benchmark.fold = fold
            split = _splits(self._samples["fold"].to_numpy(), fold)
            benchmark._samples = self._samples.assign(split=split)
            out.append(benchmark)
        return out

    def samples(self) -> Samples:
        return self._samples

    def labels(self) -> SampleLabels:
        return self._labels


def _splits(fold_of: Int[np.ndarray, " sample"], fold: int) -> Shaped[np.ndarray, " sample"]:
    """The split of each sample in `fold`, from the fold its patch belongs to."""
    train, val, test = FOLDS[fold]
    split = np.empty(len(fold_of), dtype=object)
    split[np.isin(fold_of, train)] = Split.TRAIN
    split[fold_of == val] = Split.VAL
    split[fold_of == test] = Split.TEST
    return split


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
    grids: list[GeoBox],
    patch: Int[np.ndarray, " point"],
    row: Int[np.ndarray, " point"],
    col: Int[np.ndarray, " point"],
) -> tuple[Float[np.ndarray, " point"], Float[np.ndarray, " point"]]:
    """The centres of the pixels (`row`, `col`) of the grids of `patch`, in their CRS."""
    x0 = np.array([g.affine.c for g in grids])[patch]
    y0 = np.array([g.affine.f for g in grids])[patch]
    return x0 + RESOLUTION * (col + 0.5), y0 - RESOLUTION * (row + 0.5)


def _utm_grids(footprints: gpd.GeoSeries, tiles: np.ndarray) -> list[GeoBox]:
    """The 10 m grid of each patch: its footprint in its tile's UTM zone, snapped to 10 m.

    The published footprints are exact 1,280 m squares on the UTM grid, but offset from the
    10 m lattice of the Sentinel-2 tiles the patches were cut from by a constant per tile (up
    to 3.5 m), an artefact of their reprojection to Lambert-93. Snapping to the nearest 10 m
    undoes it; a footprint that isn't such a square, or is offset by half a pixel or more,
    raises.
    """
    grids: list[GeoBox | None] = [None] * len(footprints)
    size = PATCH_SIZE * RESOLUTION
    for tile in np.unique(tiles):
        idx = np.flatnonzero(tiles == tile)
        crs = f"EPSG:326{int(str(tile).removeprefix('t')[:2]):02d}"
        utm = footprints.iloc[idx].to_crs(crs)
        bounds = utm.bounds.to_numpy()
        snapped = np.round(bounds / RESOLUTION) * RESOLUTION
        square = (
            np.allclose(bounds[:, 2] - bounds[:, 0], size, atol=0.1)
            and np.allclose(bounds[:, 3] - bounds[:, 1], size, atol=0.1)
            and np.allclose(utm.area, size**2, rtol=1e-4)  # not rotated
        )
        offset = np.abs(bounds - snapped).max()
        if not square or offset >= RESOLUTION / 2:
            raise ValueError(f"patch footprints of {tile} are not on its 10 m UTM grid")
        for i, (x0, _, _, y1) in zip(idx, snapped, strict=True):
            affine = Affine(RESOLUTION, 0, x0, 0, -RESOLUTION, y1)
            grids[i] = GeoBox((PATCH_SIZE, PATCH_SIZE), affine, crs)
    return [g for g in grids if g is not None]
