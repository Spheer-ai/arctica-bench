import argparse
import json
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from jaxtyping import Int

from arctica_bench.benchmarks import Benchmark, MockBenchmark, Split
from arctica_bench.cache import cached_subset
from arctica_bench.embeddings import EmbeddingDataset, MockEmbeddingDataset
from arctica_bench.heads import MockHead, TrainingHead
from arctica_bench.schemas import LabelledPixels, Pixels, SampleLabels, Samples

# Seed of the draw of `Benchmark.max_train_samples` train samples, fixed so that every head
# and every run trains on the same samples.
TRAIN_SAMPLE_SEED = 42

# What a head trains on (train) and is scored on (test), as `_prepare` returns them.
_Inputs = tuple[LabelledPixels, LabelledPixels]


def run(
    dataset: EmbeddingDataset,
    benchmark: Benchmark,
    head: TrainingHead,
    smoke_test_fraction: float = 1.0,
    smoke_test_seed: int = 42,
    cache_root: str | Path | None = None,
) -> dict[str, float]:
    """Subset `dataset` to `benchmark`'s locations, train `head`, score it on the test split.

    The head trains and predicts per pixel: each pixel takes the label and split of the sample
    it belongs to. A point covers one pixel. Validation samples, where a benchmark has them, are
    neither trained on nor scored. Where a benchmark sets `max_train_samples`, the head trains
    on that many train samples, drawn at random (`TRAIN_SAMPLE_SEED`). Pixels `dataset` has no
    valid embedding for are left out of training and scoring, and reported in a
    `MissingEmbeddingsWarning`. Raster benchmarks need per-pixel labels and are not supported:
    PASTIS is a point benchmark of sampled label pixels instead.

    `smoke_test_fraction` is for testing only: below its default of 1, the run uses a random
    fraction of each split's samples (at least one each, drawn with `smoke_test_seed`), and only
    those samples' embeddings are read. That checks the pipeline end to end on real data in
    seconds. The metrics are then too noisy to report, so leave it at 1 for benchmark results.

    With a `cache_root`, the embeddings read for `benchmark` are stored there and reused by later
    runs on the same dataset and benchmark (see `arctica_bench.cache`). Smoke tests bypass it.
    Without a cache only the samples used are read; with one, all of them, as the entry is shared
    by the folds of a cross-validation.
    """
    train, test = _prepare(dataset, benchmark, smoke_test_fraction, smoke_test_seed, cache_root)
    head.fit(train)
    # Metrics are per pixel, not per sample. Identical for point benchmarks (one pixel each), but
    # polygon benchmarks weight each sample by its pixel count: large polygons dominate both
    # training and the scores. Keep this in mind when comparing results across benchmark kinds.
    return head.evaluate(test, benchmark.metrics)


def run_folds(
    dataset: EmbeddingDataset,
    folds: Sequence[Benchmark],
    make_head: Callable[[], TrainingHead],
    **kwargs: Any,
) -> dict[str, float]:
    """`run` on each fold of a cross-validation with a new head, scored over all test folds.

    The folds are benchmarks with the same samples and different splits (e.g.
    `PASTIS(root).folds()`, which draws the points once), so they share one cache entry. The
    test predictions of all folds are pooled and scored once with the first fold's metrics, as
    the PASTIS paper sums the confusion matrices of its folds: pooled mIoU is not the mean of
    the folds' mIoU. This is the one place predictions leave a head, as pooling needs them.
    `kwargs` go to `run`.
    """
    y_true, y_pred = [], []
    for benchmark in folds:
        train, test = _prepare(dataset, benchmark, **kwargs)
        y_true.append(test["label"].values)
        y_pred.append(make_head().fit(train).predict(test).values)
    true, pred = np.concatenate(y_true), np.concatenate(y_pred)
    return {name: float(metric(true, pred)) for name, metric in folds[0].metrics.items()}


def _prepare(
    dataset: EmbeddingDataset,
    benchmark: Benchmark,
    smoke_test_fraction: float = 1.0,
    smoke_test_seed: int = 42,
    cache_root: str | Path | None = None,
) -> _Inputs:
    """Read the embeddings a head trains and is scored on, labelled, split into train and test."""
    if not 0.0 < smoke_test_fraction <= 1.0:
        raise ValueError(f"smoke_test_fraction must be in (0, 1], got {smoke_test_fraction}")
    samples, labels = benchmark.samples(), benchmark.labels()
    keep = _used_rows(samples["split"].to_numpy(), benchmark.max_train_samples)
    if smoke_test_fraction < 1.0:
        keep = keep[_smoke_test_rows(samples.iloc[keep], smoke_test_fraction, smoke_test_seed)]
    if cache_root is not None and smoke_test_fraction == 1.0:
        # The entry holds every sample: it is shared by the folds of a cross-validation, and the
        # samples one fold leaves out are another's train or test samples.
        pixels = _select(cached_subset(dataset, samples, benchmark.name, cache_root), keep)
    else:
        pixels = dataset.subset(samples.iloc[keep].reset_index(drop=True))
    samples, labels = _subsample(samples, labels, keep)
    classes = getattr(benchmark, "classes", None)  # label names, where the benchmark has them
    report = missing_embeddings_report(
        dataset.name, pixels, samples, labels, None if classes is None else list(classes)
    )
    if report:
        warnings.warn(report, MissingEmbeddingsWarning, stacklevel=3)

    # Attach each sample's label and split to its pixels, through their `sample` coord.
    split = xr.DataArray(samples["split"].to_numpy(), dims="sample")
    pixels = pixels.assign_coords(
        label=labels.isel(sample=pixels["sample"]).variable,
        split=split.isel(sample=pixels["sample"]).variable,
    )
    train = pixels.isel(pixel=pixels["split"] == Split.TRAIN)
    return train, pixels.isel(pixel=pixels["split"] == Split.TEST)


def _used_rows(split: np.ndarray, max_train: int | None) -> Int[np.ndarray, " sample"]:
    """The rows a run trains or is scored on: not validation, and at most `max_train` train."""
    keep = split != Split.VAL
    train = np.flatnonzero(split == Split.TRAIN)
    if max_train is not None and len(train) > max_train:
        rng = np.random.default_rng(TRAIN_SAMPLE_SEED)
        keep[np.setdiff1d(train, rng.choice(train, max_train, replace=False))] = False
    return np.flatnonzero(keep)


def _select(pixels: Pixels, keep: Int[np.ndarray, " sample"]) -> Pixels:
    """The pixels of the samples `keep`, renumbered to their positions in `keep`."""
    missing = pixels.attrs.get("missing_pixels")
    n = len(missing) if missing is not None else int(pixels["sample"].max(initial=-1)) + 1
    position = np.full(max(n, int(keep.max(initial=-1)) + 1), -1)
    position[keep] = np.arange(len(keep))
    new = position[pixels["sample"].values]
    out = pixels.isel(pixel=new >= 0).assign_coords(sample=("pixel", new[new >= 0]))
    if missing is not None:
        out.attrs["missing_pixels"] = np.asarray(missing)[keep]
    return out


class MissingEmbeddingsWarning(UserWarning):
    """Some benchmark samples did not get all of their pixels from the embedding dataset."""


def missing_embeddings_report(
    dataset: str,
    pixels: Pixels,
    samples: Samples,
    labels: SampleLabels,
    classes: Sequence[object] | None = None,
) -> str | None:
    """Describe the pixels and samples `dataset` could not embed, or None if there are none.

    A sample is affected if it lost any pixel. The counts are broken down by split, and by class
    within each split, each as a fraction of all samples (or pixels) in that group, so the reader
    can judge whether the scores are still representative. `classes` names the label indices.
    """
    n = len(samples)
    missing_px = np.asarray(pixels.attrs.get("missing_pixels", np.zeros(n, dtype=np.int64)))
    got_px = np.bincount(pixels["sample"].values, minlength=n)
    lost = missing_px > 0
    empty = got_px == 0
    affected = lost | empty
    if not affected.any():
        return None
    expected_px = got_px + missing_px
    split = samples["split"].to_numpy()
    label = labels.values

    def frac(part: int, whole: int) -> str:
        return f"{part:,} / {whole:,} ({100 * part / whole if whole else 0:.2f}%)"

    def row(name: str, mask: np.ndarray) -> str:
        return (
            f"  {name:<28} {frac(int(affected[mask].sum()), int(mask.sum())):>26}"
            f" {int(empty[mask].sum()):>10,}"
            f" {frac(int(missing_px[mask].sum()), int(expected_px[mask].sum())):>26}"
        )

    everything = np.ones(n, dtype=bool)
    lines = [
        f"MISSING EMBEDDINGS: {dataset} has no valid embedding for"
        f" {frac(int(missing_px.sum()), int(expected_px.sum()))} pixels of this benchmark,"
        f" affecting {frac(int(affected.sum()), n)} samples ({int(empty.sum()):,} of them"
        " without any pixel). These pixels are left out of training and scoring; check below"
        " whether the results are still representative.",
        f"  {'split / class':<28} {'samples affected':>26} {'no pixels':>10}"
        f" {'pixels missing':>26}",
        row("all", everything),
    ]
    for s in Split:
        in_split = split == s
        if not in_split.any():
            continue
        lines.append(row(str(s), in_split))
        for c in np.unique(label[in_split & affected]):
            name = str(classes[int(c)]) if classes is not None else str(c)
            lines.append(row(f"  {name}", in_split & (label == c)))
    return "\n".join(lines)


def _smoke_test_subsample(
    samples: Samples, labels: SampleLabels, fraction: float, seed: int
) -> tuple[Samples, SampleLabels]:
    """Keep a random `fraction` of each split's samples, renumbering the `sample` coord."""
    return _subsample(samples, labels, _smoke_test_rows(samples, fraction, seed))


def _smoke_test_rows(samples: Samples, fraction: float, seed: int) -> Int[np.ndarray, " sample"]:
    """A random `fraction` of each split's rows (at least one each), sorted."""
    rng = np.random.default_rng(seed)
    split = samples["split"].to_numpy()
    keep = []
    for s in Split:
        rows = np.flatnonzero(split == s)
        if len(rows):
            keep.append(rng.choice(rows, max(1, round(fraction * len(rows))), replace=False))
    return np.sort(np.concatenate(keep))


def _subsample(
    samples: Samples, labels: SampleLabels, keep: Int[np.ndarray, " sample"]
) -> tuple[Samples, SampleLabels]:
    """The rows `keep` of `samples` and `labels`, renumbering the `sample` coord."""
    samples = samples.iloc[keep].reset_index(drop=True)
    labels = labels.isel(sample=keep).assign_coords(sample=np.arange(len(keep)))
    return samples, labels


def main() -> None:
    argparse.ArgumentParser(
        prog="arctica-bench",
        description="Smoke check: run a mock benchmark on random mock embeddings and print its"
        " scores, which mean nothing. Real benchmarks are run with scripts/update_results.py.",
    ).parse_args()
    metrics = run(MockEmbeddingDataset(), MockBenchmark(), MockHead())
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
