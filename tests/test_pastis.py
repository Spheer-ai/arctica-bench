import os
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import MultiPolygon, box

from arctica_bench.benchmarks import PASTIS, Split, pastis
from arctica_bench.benchmarks._download import extract_remote

# Patch id -> (fold, tile, lower-left corner in the tile's UTM zone). The corners are off the
# 10 m lattice by a constant per tile, as in the published footprints.
PATCHES = {
    10001: (1, "t31tfj", (600_000 + 9.1, 4_800_000 + 3.5)),
    10000: (2, "t31tfj", (601_280 + 9.1, 4_800_000 + 3.5)),
    20000: (3, "t32ulu", (300_000 + 2.3, 5_300_000 + 0.5)),
    20001: (4, "t32ulu", (301_280 + 2.3, 5_300_000 + 0.5)),
    30000: (5, "t30uxv", (624_890 + 2.4, 5_498_240 + 0.6)),
}
SIZE = 128 * 10.0


def _footprint(tile: str, corner: tuple[float, float], size: float = SIZE) -> MultiPolygon:
    x, y = corner
    crs = f"EPSG:326{tile[1:3]}"
    square = gpd.GeoSeries([box(x, y, x + size, y + size)], crs=crs).to_crs("EPSG:2154")
    return MultiPolygon([square.iloc[0]])


def _target(patch: int) -> np.ndarray:
    rng = np.random.default_rng(patch)
    return rng.integers(0, 20, (3, 128, 128)).astype(np.uint8)  # 19 is void


def _write_root(
    root: Path,
    patches: dict[int, tuple[int, str, tuple[float, float]]] = PATCHES,
    size: float = SIZE,
) -> None:
    (root / "ANNOTATIONS").mkdir(parents=True)
    meta = gpd.GeoDataFrame(
        {
            "ID_PATCH": list(patches),
            "Fold": [f for f, _, _ in patches.values()],
            "TILE": [t for _, t, _ in patches.values()],
        },
        geometry=[_footprint(t, c, size) for _, t, c in patches.values()],
        crs="EPSG:2154",
    )
    meta.to_file(root / "metadata.geojson", driver="GeoJSON")
    for patch in patches:
        np.save(root / "ANNOTATIONS" / f"TARGET_{patch}.npy", _target(patch))


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    _write_root(root / "pastis")
    return root


def _footprints(data_root: Path) -> gpd.GeoDataFrame:
    meta = gpd.read_file(data_root / "pastis" / "metadata.geojson")
    return gpd.GeoDataFrame(meta.sort_values("ID_PATCH", ignore_index=True))


def test_samples_are_label_pixel_centres(data_root: Path):
    benchmark = PASTIS(data_root, n_points=5000)
    samples, labels = benchmark.samples(), benchmark.labels()
    assert len(samples) == len(labels) == 5000
    assert set(samples.geom_type) == {"Point"}
    assert samples.crs == "EPSG:2154"
    assert set(samples["year"]) == {2019}
    assert list(samples["patch"]) == sorted(samples["patch"])
    assert labels.dims == ("sample",)
    assert list(labels["sample"].values) == list(range(5000))
    # Each point lies at the centre of a pixel of its patch's 10 m UTM grid, and has its label.
    meta = _footprints(data_root)
    grids = dict(
        zip(
            meta["ID_PATCH"], pastis._utm_grids(meta.geometry, meta["TILE"].to_numpy()), strict=True
        )
    )
    for patch in PATCHES:
        mine = (samples["patch"] == patch).to_numpy()
        grid = grids[patch]
        assert grid.crs is not None
        xy = samples[mine].to_crs(grid.crs.to_wkt()).get_coordinates().to_numpy()
        col, row = ~grid.affine @ (xy[:, 0], xy[:, 1])
        np.testing.assert_allclose(col % 1, 0.5, atol=1e-6)
        np.testing.assert_allclose(row % 1, 0.5, atol=1e-6)
        target = _target(patch)[0]
        expected = target[np.floor(row).astype(int), np.floor(col).astype(int)]
        np.testing.assert_array_equal(labels.values[mine], expected)
    assert set(np.unique(labels)) <= set(range(19))  # void (19) is never drawn
    assert len(benchmark.classes) == 19


def test_all_labelled_pixels_when_asking_for_more(data_root: Path):
    labelled = sum(int((_target(p)[0] != pastis.VOID).sum()) for p in PATCHES)
    assert len(PASTIS(data_root, n_points=10**9).samples()) == labelled


def test_draw_is_fixed_by_the_seed(data_root: Path):
    first = PASTIS(data_root, n_points=1000).samples().geometry
    assert first.geom_equals(PASTIS(data_root, n_points=1000).samples().geometry).all()
    assert not first.geom_equals(PASTIS(data_root, n_points=1000, seed=1).samples().geometry).all()


@pytest.mark.parametrize("fold", list(pastis.FOLDS))
def test_folds_follow_the_paper(data_root: Path, fold: int):
    samples = PASTIS(data_root, fold=fold, n_points=2000).samples()
    train, val, test = pastis.FOLDS[fold]
    fold_of = [PATCHES[int(patch)][0] for patch in samples["patch"]]
    expected = [
        Split.TRAIN if f in train else Split.VAL if f == val else Split.TEST for f in fold_of
    ]
    assert list(samples["split"]) == expected
    assert list(samples["fold"]) == fold_of


def test_folds_share_the_points(data_root: Path):
    benchmark = PASTIS(data_root, n_points=2000)
    folds = benchmark.folds()
    assert [b.fold for b in folds] == [1, 2, 3, 4, 5]
    for b in folds:
        alone = PASTIS(data_root, fold=b.fold, n_points=2000).samples()
        assert list(b.samples()["split"]) == list(alone["split"])
        assert b.samples().geometry.geom_equals(alone.geometry).all()
        assert b.labels() is benchmark.labels()
    # Every point is a test point in exactly one fold.
    test = np.sum([(b.samples()["split"] == Split.TEST).to_numpy() for b in folds], axis=0)
    assert set(test.tolist()) == {1}
    assert benchmark.samples()["split"].equals(PASTIS(data_root, n_points=2000).samples()["split"])


def test_train_cap():
    assert PASTIS.max_train_samples == 200_000


def test_unknown_fold_raises(data_root: Path):
    with pytest.raises(ValueError, match="fold"):
        PASTIS(data_root, fold=6)


def test_grids_snap_to_the_utm_lattice(data_root: Path):
    meta = _footprints(data_root)
    grids = pastis._utm_grids(meta.geometry, meta["TILE"].to_numpy())
    for patch, grid in zip(meta["ID_PATCH"], grids, strict=True):
        _, tile, (x, y) = PATCHES[patch]
        assert grid.crs is not None and grid.crs.epsg == int(f"326{tile[1:3]}")
        assert grid.shape == (128, 128)
        assert grid.affine.c == round(x / 10) * 10
        assert grid.affine.f == round(y / 10) * 10 + SIZE
        assert (grid.affine.a, grid.affine.e) == (10.0, -10.0)


def test_footprint_that_is_not_a_patch_raises(tmp_path: Path):
    _write_root(tmp_path / "pastis", {1: (1, "t31tfj", (600_000.0, 4_800_000.0))}, size=1270.0)
    with pytest.raises(ValueError, match="not on its 10 m UTM grid"):
        PASTIS(tmp_path)


def _zip(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)


def test_extract_remote_takes_only_picked_members(tmp_path: Path):
    archive = tmp_path / "a.zip"
    _zip(archive, {"P/keep.txt": b"keep", "P/sub/also.txt": b"also", "P/skip.bin": b"x" * 100})
    root = tmp_path / "out"
    extract_remote(str(archive), root, lambda m: m.endswith(".txt"), strip="P/")
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) == [
        "keep.txt",
        "sub/also.txt",
    ]
    assert (root / "keep.txt").read_bytes() == b"keep"


def test_extract_remote_skips_complete_files_and_redoes_partial_ones(tmp_path: Path):
    archive = tmp_path / "a.zip"
    _zip(archive, {"done.txt": b"done", "short.txt": b"complete"})
    root = tmp_path / "out"
    root.mkdir()
    (root / "done.txt").write_bytes(b"DONE")  # same size: taken as complete
    (root / "short.txt").write_bytes(b"part")
    extract_remote(str(archive), root, lambda m: True)
    assert (root / "done.txt").read_bytes() == b"DONE"
    assert (root / "short.txt").read_bytes() == b"complete"
    assert not list(root.glob("*.part"))


@pytest.mark.skipif(not os.environ.get("ARCTICA_NETWORK_TESTS"), reason="needs network")
def test_pastis_live_metadata(tmp_path: Path):
    extract_remote(pastis.ZENODO_URL, tmp_path, lambda m: m.endswith("metadata.geojson"), "PASTIS/")
    meta = gpd.read_file(tmp_path / "metadata.geojson")
    assert len(meta) == 2433
    assert sorted(meta["Fold"].unique()) == [1, 2, 3, 4, 5]
    pastis._utm_grids(meta.geometry, meta["TILE"].to_numpy())  # all on the lattice
