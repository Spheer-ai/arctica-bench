import json
import os
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from shapely.geometry import box

from arctica_bench import MissingEmbeddingsWarning, run
from arctica_bench.benchmarks import PLANTEUR, Split, planteur
from arctica_bench.embeddings import MockEmbeddingDataset
from arctica_bench.heads import KNNHead

# Patch id -> (island, official split, UTM CRS, upper-left corner), written out of id order.
PATCHES = {
    3: ("Réunion", "train", "EPSG:32740", (340_000.0, 7_660_000.0)),
    0: ("Guadeloupe", "train", "EPSG:32620", (640_000.0, 1_800_000.0)),
    5: ("Saint-Martin", "train", "EPSG:32620", (500_000.0, 2_000_000.0)),
    1: ("Martinique", "val", "EPSG:32620", (700_000.0, 1_620_000.0)),
    4: ("Mayotte", "test", "EPSG:32738", (510_000.0, 8_580_000.0)),
    2: ("Guyane", "test", "EPSG:32622", (167_680.0, 600_320.0)),
}
SIZE = 32  # pixels per patch side (128 in the real data)


def _target(patch: int) -> np.ndarray:
    rng = np.random.default_rng(patch)
    target = rng.integers(0, 8, (SIZE, SIZE)).astype(np.uint8)
    target[rng.random((SIZE, SIZE)) < 0.1] = planteur.VOID
    return target


def _loio() -> dict:
    """Per island: test its patches, the first other non-Saint-Martin patch val, the rest train."""
    folds = {}
    for island in planteur.ISLANDS.values():
        test = [p for p, (i, *_) in PATCHES.items() if i == island]
        rest = [p for p in PATCHES if p not in test]
        val = [next(p for p in rest if PATCHES[p][0] != "Saint-Martin")]
        folds[island] = {"train": [p for p in rest if p not in val], "val": val, "test": test}
    return {"scheme": "leave-one-island-out", "folds": folds}


def _write_root(root: Path) -> None:
    (root / "ANNOTATIONS_GEOTIFF").mkdir(parents=True)
    (root / "splits").mkdir()
    footprints = []
    for patch, (_, _, crs, (x, y)) in PATCHES.items():
        profile = {"driver": "GTiff", "height": SIZE, "width": SIZE, "count": 1, "dtype": "uint8"}
        profile |= {"crs": crs, "transform": Affine(10.0, 0, x, 0, -10.0, y), "nodata": 255}
        with rasterio.open(
            root / "ANNOTATIONS_GEOTIFF" / f"TARGET_{patch}.tif", "w", **profile
        ) as f:
            f.write(_target(patch), 1)
        square = box(x, y - 10 * SIZE, x + 10 * SIZE, y)
        footprints.append(gpd.GeoSeries([square], crs=crs).to_crs("EPSG:4326").iloc[0])
    meta = gpd.GeoDataFrame(
        {
            "ID_PATCH": list(PATCHES),
            "Island": [i for i, *_ in PATCHES.values()],
            "split": [s for _, s, *_ in PATCHES.values()],
            "Fold": [{"train": 1, "val": 4, "test": 5}[s] for _, s, *_ in PATCHES.values()],
        },
        geometry=footprints,
        crs="EPSG:4326",
    )
    meta.to_file(root / "metadata.geojson", driver="GeoJSON")
    (root / "splits" / "loio.json").write_text(json.dumps(_loio()))


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    _write_root(root / "planteur")
    return root


def test_samples_are_label_pixel_centres(data_root: Path):
    benchmark = PLANTEUR(data_root, n_points=3000)
    samples, labels = benchmark.samples(), benchmark.labels()
    assert len(samples) == len(labels) == 3000
    assert set(samples.geom_type) == {"Point"}
    assert samples.crs == "EPSG:4326"
    assert set(samples["year"]) == {2019}
    assert list(samples["patch"]) == sorted(samples["patch"])
    assert labels.dims == ("sample",)
    assert list(labels["sample"].values) == list(range(3000))
    # Each point lies at the centre of a pixel of its patch's grid, in every UTM zone, and has
    # that pixel's label.
    for patch, (island, _, crs, (x, y)) in PATCHES.items():
        mine = (samples["patch"] == patch).to_numpy()
        assert mine.any()
        assert set(samples.loc[mine, "island"]) == {island}
        xy = samples[mine].to_crs(crs).get_coordinates().to_numpy()
        col, row = (xy[:, 0] - x) / 10, (y - xy[:, 1]) / 10
        np.testing.assert_allclose(col % 1, 0.5, atol=1e-6)
        np.testing.assert_allclose(row % 1, 0.5, atol=1e-6)
        expected = _target(patch)[np.floor(row).astype(int), np.floor(col).astype(int)]
        np.testing.assert_array_equal(labels.values[mine], expected)
    assert set(np.unique(labels)) == set(range(8))  # void is never drawn
    assert len(benchmark.classes) == 8


def test_all_labelled_pixels_when_asking_for_more(data_root: Path):
    labelled = sum(int((_target(p) != planteur.VOID).sum()) for p in PATCHES)
    assert len(PLANTEUR(data_root, n_points=10**9).samples()) == labelled


def test_draw_is_fixed_by_the_seed(data_root: Path):
    first = PLANTEUR(data_root, n_points=1000).samples().geometry
    assert first.geom_equals(PLANTEUR(data_root, n_points=1000).samples().geometry).all()
    other = PLANTEUR(data_root, n_points=1000, seed=1).samples().geometry
    assert not first.geom_equals(other).all()


def test_official_split_is_the_metadata_split(data_root: Path):
    samples = PLANTEUR(data_root, n_points=2000).samples()
    assert list(samples["split"]) == [Split(PATCHES[p][1]) for p in samples["patch"]]


@pytest.mark.parametrize("held_out", list(planteur.ISLANDS))
def test_leave_one_island_out_tests_on_the_island(data_root: Path, held_out: str):
    samples = PLANTEUR(data_root, held_out=held_out, n_points=2000).samples()
    test = samples["split"] == Split.TEST
    assert set(samples.loc[test, "island"]) == {planteur.ISLANDS[held_out]}
    assert (samples.loc[samples["island"] == "Saint-Martin", "split"] == Split.TRAIN).all()
    assert len(set(samples.loc[samples["split"] == Split.VAL, "patch"])) == 1


def test_all_variants_share_the_points_and_name(data_root: Path):
    official = PLANTEUR(data_root, n_points=2000)
    for held_out in planteur.ISLANDS:
        variant = PLANTEUR(data_root, held_out=held_out, n_points=2000)
        assert variant.name == official.name == "planteur"
        assert variant.samples().geometry.geom_equals(official.samples().geometry).all()
        np.testing.assert_array_equal(variant.labels(), official.labels())


def test_unknown_island_raises(data_root: Path):
    with pytest.raises(ValueError, match="held_out"):
        PLANTEUR(data_root, held_out="corsica")


def test_patch_missing_from_the_fold_raises(tmp_path: Path):
    _write_root(tmp_path / "planteur")
    path = tmp_path / "planteur" / "splits" / "loio.json"
    loio = json.loads(path.read_text())
    loio["folds"]["Mayotte"]["train"].remove(5)
    path.write_text(json.dumps(loio))
    with pytest.raises(ValueError, match="without a split"):
        PLANTEUR(tmp_path, held_out="mayotte")


def test_miou_counts_absent_classes_as_zero():
    metrics = PLANTEUR.metrics
    y = np.array([0, 0, 1, 1])
    assert metrics["miou"](y, y) == pytest.approx(2 / 8)
    assert metrics["accuracy"](y, y) == 1.0


def test_train_cap():
    assert PLANTEUR.max_train_samples == 200_000


def test_variants_share_one_cache_entry(data_root: Path, tmp_path: Path):
    dataset, cache = MockEmbeddingDataset(dim=8), tmp_path / "cache"
    for held_out in [None, "guadeloupe", "guyane"]:
        benchmark = PLANTEUR(data_root, held_out=held_out, n_points=2000)
        with warnings.catch_warnings():
            warnings.simplefilter("error", MissingEmbeddingsWarning)
            metrics = run(dataset, benchmark, KNNHead(), cache_root=cache)
        assert set(metrics) == {"accuracy", "miou", "f1_macro"}
        assert 0.0 <= metrics["miou"] <= 1.0
    assert [p.name for p in (cache / dataset.name).iterdir()] == ["planteur.zarr"]


@pytest.mark.skipif(not os.environ.get("ARCTICA_NETWORK_TESTS"), reason="needs network")
def test_planteur_live_metadata_and_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "planteur"
    monkeypatch.setattr(planteur, "FILES", ["metadata.geojson", "splits/loio.json"])
    planteur.download_planteur(root)
    meta = gpd.read_file(root / "metadata.geojson")
    assert len(meta) == 2750
    assert meta["split"].value_counts().to_dict() == {"train": 1896, "test": 443, "val": 411}
    folds = json.loads((root / "splits" / "loio.json").read_text())["folds"]
    assert set(planteur.ISLANDS.values()) == set(folds)
    for fold in folds.values():
        assert sorted(sum(fold.values(), [])) == sorted(meta["ID_PATCH"].astype(int))
