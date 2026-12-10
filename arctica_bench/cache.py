"""On-disk cache of `EmbeddingDataset.subset` results, so a benchmark's embeddings are read once.

An entry holds the pixels one dataset returned for one benchmark's samples, as a Zarr store at
`<cache_root>/<dataset name>/<benchmark name>.zarr`. Labels and splits are not cached: `run`
attaches them after loading, so one entry serves every head, and every fold of a
cross-validation. Each entry records a fingerprint of the samples it was read for (geometry,
CRS and year); an entry whose fingerprint no longer matches is read again and overwritten.
Large benchmarks are read and written `READ_BATCH_SAMPLES` samples at a time, which bounds the
memory of a read (PASTIS has 5 M point samples).

The fingerprint cannot tell whether the dataset itself changed under the same name (e.g.
reprocessed embeddings). So on every hit a few random samples are read afresh and compared
with the entry; if they differ, a `StaleCacheWarning` is raised and the entry is replaced.
"""

import hashlib
import os
import shutil
import uuid
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

from arctica_bench.embeddings import EmbeddingDataset
from arctica_bench.schemas import Pixels, Samples

# Samples read afresh on every cache hit, to check the entry still matches the dataset.
SPOT_CHECK_SAMPLES = 10

# Pixels per Zarr chunk: ~32 MB of float32 embeddings at 128 bands.
_CHUNK_PIXELS = 2**16

# Samples read per `subset` call when filling an entry. A read of ~400k PASTIS points from
# TESSERA peaks at ~5.4 GB.
READ_BATCH_SAMPLES = 400_000


class StaleCacheWarning(UserWarning):
    """A cache entry no longer matches what its dataset returns, so it is read again."""


def cached_subset(
    dataset: EmbeddingDataset,
    samples: Samples,
    benchmark: str,
    cache_root: str | Path,
    spot_check: int = SPOT_CHECK_SAMPLES,
    batch: int = READ_BATCH_SAMPLES,
) -> Pixels:
    """`dataset.subset(samples)`, from the cache if it has an entry for these samples.

    On a miss the embeddings are read, `batch` samples at a time, and stored under `cache_root`
    before returning. On a hit, `spot_check` random samples are read afresh and must match the
    entry.
    """
    path = Path(cache_root) / dataset.name / f"{benchmark}.zarr"
    fingerprint = samples_fingerprint(samples)
    if path.exists():
        ds = xr.open_dataset(
            path,
            engine="zarr",
            decode_coords=True,
            chunks={},
            consolidated=False,
            create_default_indexes=False,  # `_from_dataset` restores the original ones
        )
        if ds.attrs.get("fingerprint") == fingerprint:
            cached = _from_dataset(ds.load())
            if _spot_check(dataset, samples, cached, spot_check):
                return cached
            warnings.warn(
                f"cached embeddings at {path} differ from what {dataset.name} returns now;"
                " reading them again",
                StaleCacheWarning,
                stacklevel=2,
            )
        ds.close()
    _write(dataset, samples, path, fingerprint, batch)
    ds = xr.open_dataset(
        path, engine="zarr", decode_coords=True, consolidated=False, create_default_indexes=False
    )
    return _from_dataset(ds.load())


def samples_fingerprint(samples: Samples) -> str:
    """A hash of what `subset` reads for `samples`: their geometry, CRS and year.

    The split is left out: it doesn't change what is read, and leaving it out lets the folds of
    a cross-validation, which differ only in their splits, share one entry.
    """
    h = hashlib.sha256()
    h.update(str(samples.crs).encode())
    for wkb in samples.geometry.to_wkb():
        h.update(wkb)
    h.update(samples["year"].to_numpy(dtype=np.int64).tobytes())
    return h.hexdigest()


def _spot_check(dataset: EmbeddingDataset, samples: Samples, cached: Pixels, n: int) -> bool:
    """Whether `n` random samples read afresh match their pixels in `cached`."""
    if n <= 0 or len(samples) == 0:
        return True
    picked = np.sort(np.random.default_rng().choice(len(samples), min(n, len(samples)), False))
    fresh = dataset.subset(samples.iloc[picked].reset_index(drop=True))
    old = cached.isel(pixel=np.isin(cached["sample"].values, picked))
    # Renumber to the rows of the picked subset, as `subset` numbers `fresh`.
    old = old.assign_coords(sample=("pixel", np.searchsorted(picked, old["sample"].values)))
    if set(old.dims) != set(fresh.dims) or not old.equals(fresh.transpose(*old.dims)):
        return False
    missing = cached.attrs.get("missing_pixels")
    fresh_missing = fresh.attrs.get("missing_pixels")
    if missing is None or fresh_missing is None:
        return missing is None and fresh_missing is None
    return np.array_equal(np.asarray(missing)[picked], fresh_missing)


def _write(
    dataset: EmbeddingDataset, samples: Samples, path: Path, fingerprint: str, batch: int
) -> None:
    """Read `samples` from `dataset`, `batch` at a time, and store them at `path`, atomically.

    Each batch is appended to a store next to `path`, which is renamed into place once complete:
    an interrupted write leaves only a temporary store behind, never a partial entry.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        missing: list[np.ndarray] = []
        header: dict[str, object] = {}  # the store's attributes, rewritten by every write
        for start in range(0, max(len(samples), 1), batch):
            pixels = dataset.subset(samples.iloc[start : start + batch].reset_index(drop=True))
            pixels = pixels.assign_coords(sample=("pixel", pixels["sample"].values + start))
            attrs = dict(pixels.attrs)
            if (m := attrs.pop("missing_pixels", None)) is not None:
                missing.append(np.asarray(m))
            if start and not pixels.sizes["pixel"]:
                continue
            ds = pixels.to_dataset(name="embeddings")
            ds["embeddings"].attrs = {}
            if start:
                ds.attrs = header
                ds.to_zarr(tmp, append_dim="pixel", consolidated=False)
                continue
            header = {
                **attrs,
                "fingerprint": fingerprint,
                "name": pixels.name,
                "indexes": list(pixels.xindexes),
            }
            ds.attrs = header
            chunks = (_CHUNK_PIXELS, pixels.sizes["band"])
            if pixels.dims != ("pixel", "band"):
                chunks = chunks[::-1]
            ds.to_zarr(
                tmp, mode="w", consolidated=False, encoding={"embeddings": {"chunks": chunks}}
            )
        if missing:
            # Not on a `sample` dim: that name is taken by the `sample` coord on `pixel`.
            counts = xr.Dataset(
                {"missing_pixels": ("location", np.concatenate(missing))}, attrs=header
            )
            counts.to_zarr(tmp, mode="a", consolidated=False)
        if path.exists():  # a stale entry, fingerprinted for other samples
            shutil.rmtree(path)
        os.replace(tmp, path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _from_dataset(ds: xr.Dataset) -> Pixels:
    """The `Pixels` that `_write` stored in `ds`."""
    attrs = {k: v for k, v in ds.attrs.items() if k not in ("fingerprint", "name", "indexes")}
    if "missing_pixels" in ds:
        attrs["missing_pixels"] = ds["missing_pixels"].values
    pixels = ds["embeddings"].rename(ds.attrs.get("name")).assign_attrs(attrs)
    for name in ds.attrs.get("indexes", []):
        pixels = pixels.set_xindex(name)
    return pixels
