# arctica-bench

Benchmarking tool for frozen embedding models — no finetuning allowed.

## Environment

- Managed with [uv](https://docs.astral.sh/uv/); Python 3.14 (`requires-python` in `pyproject.toml`).
- Library layout: package code in `arctica_bench/` (flat layout, no `src/`), tests in `tests/`.
- Core deps: geopandas, xarray, dask, numpy, scikit-learn, zarr, odc-geo, rioxarray, huggingface_hub (+ fsspec/s3fs for remote stores). Dev deps (group `dev`): pytest, ruff, pyright.
- Add deps with `uv add <pkg>` (or `uv add --dev <pkg>`); never edit `uv.lock` by hand.
- Real benchmark runs: pass `cache_root` to `run()` (or `--cache-root` to
  `scripts/update_results.py`) to cache embeddings, and `--data-root` for the downloaded
  benchmark data (PASTIS and PLANTEUR go in `pastis/` and `planteur/` under it). Both need
  plenty of disk space.

## Conventions

- Prefer `xarray.DataArray` over using dask, numpy or zarr directly, especially in public
  interfaces (arguments and return values). Only drop down to the lower-level libraries where
  xarray can't do the job, and keep that inside the implementation (e.g. a polygon mask
  computed with numpy/shapely, applied back to a `DataArray`).
- Standard dims and coords:
  - `sample`: one benchmark sample (a row of `Benchmark.samples()`). Its coord is the row's
    positional index, never the GeoDataFrame index. `Benchmark.labels()` has dims `(sample,)`.
  - `pixel`: one embedding pixel, in long format. Embeddings have dims `(pixel, band)`. `pixel`
    has no index, since several pixels can share a sample; per-pixel metadata lives in coords on
    `pixel`: `sample` (which sample it belongs to), `x`, `y`, `year`, and in `run()` also
    `label` and `split`.
- Type hints: annotate DataArrays and GeoDataFrames that cross module boundaries with the
  aliases in `arctica_bench/schemas.py` (`Pixels`, `LabelledPixels`, `Samples`, ...), and numpy
  arrays with jaxtyping (`Float[np.ndarray, "pixel band"]`; prefix a single dim with a space,
  `" pixel"`, so ruff doesn't read it as a name). The tests check all of them at runtime with
  beartype (`tests/conftest.py`), so a hint that lies fails the tests.
- Keep related per-row values in one `DataArray` as coords on its row dim, not as parallel
  arrays. E.g. heads take a single pixel array with a `label` coord (`fit(train)`,
  `evaluate(test, metrics)`) instead of `(x, y)`, so features and labels can't get out of step.
  Spread per-sample values to pixels with vectorised indexing:
  `labels.isel(sample=pixels["sample"])`.
- Select rows with boolean `isel` on a coord (`pixels.isel(pixel=pixels["split"] == Split.TEST)`)
  rather than numpy masks over separate arrays.
- Don't pass predictions around: a head scores itself in `evaluate`, using the benchmark's
  `metrics` mapping (name → sklearn-style `metric(y_true, y_pred)`).
- Reading GeoZarr: use `xr.open_dataarray(..., engine="zarr", decode_coords=True, chunks={})`
  wherever possible. Fall back to `xr.open_dataset` (same arguments) only when the store has
  several data variables. Never use `xr.open_zarr`.
  - Large (e.g. global 10 m) stores: don't load the x/y coordinate arrays
    (`drop_variables=["x", "y"]`, `create_default_indexes=False`); derive pixel positions from
    the CRS and affine transform (odc-geo `GeoBox`). There, `chunks={}` gives a dask graph of
    ~10⁹ chunks that hangs on compute, so use `chunks=None` (xarray lazy indexing). Use
    `open_dataset` when the georeferencing lives in group attributes, which `open_dataarray`
    drops. See `arctica_bench/embeddings/geozarr.py`.
- Reading COGs: `rioxarray.open_rasterio(href, chunks=None, cache=False, lock=False)` inside
  `rasterio.Env(...)`, one handle per read (GDAL datasets aren't thread-safe; GDAL caches the
  header), then `.isel` the window and `.load()`. Batch reads per COG tile. See
  `arctica_bench/embeddings/stac.py`.
- Shared subsetting steps (pixels a geometry covers, grouping by block, threaded reads,
  dropping invalid pixels) live in `arctica_bench/embeddings/subset.py`; new raster datasets
  use them and implement only the read.
- Embedding cache (`arctica_bench/cache.py`): `run(..., cache_root=...)` stores each
  `dataset.subset(samples)` result at `<cache_root>/<dataset.name>/<benchmark.name>.zarr`, with a
  fingerprint of the samples (geometry, CRS, year; not the split, so the folds of a cross-validation share an entry); a mismatching entry is read again and
  overwritten. Labels and splits are attached after loading, so one entry serves every head. Entries are filled 400,000 samples at a time (`READ_BATCH_SAMPLES`).
  On every hit ~10 random samples are read afresh and compared with the entry, catching a
  dataset that changed under the same name (`StaleCacheWarning`, then a full re-read).
  Smoke tests bypass the cache. Writes go to a temporary store renamed into place, so an
  interrupted run never leaves a partial entry. Dataset and benchmark names must be unique.
- PASTIS is a point benchmark: 5 M label pixels drawn once (fixed seed), each a point at its pixel's centre, which takes the embedding pixel it falls in (no averaging). Its folds share one draw (`PASTIS.folds()`) and one cache entry. Validation samples (`Split.VAL`) are neither read (without a cache) nor trained on or scored; `Benchmark.max_train_samples` caps the train samples (PASTIS: 200,000). Heads are per-pixel scikit-learn models only: no CNNs or other models that see a pixel's neighbourhood. PLANTEUR follows the same design: 5 M label pixels drawn once, its official split and five leave-one-island-out folds (`held_out`) are six benchmarks with the same points and the same name, `planteur`, so they share one cache entry.
- Gated Hugging Face data: never handle tokens in code or config; `huggingface_hub.get_token()`
  finds `HF_TOKEN` or the `hf auth login` token. Check access up front with
  `embeddings/huggingface.check_access` so users get a "request access" error, not a GDAL one.

## Commands

```bash
uv sync                    # create/update .venv from uv.lock
uv run pytest              # run tests
uv run ruff check .        # lint (add --fix to autofix)
uv run ruff format .       # format
uv run pyright             # type check
uvx pre-commit run --all-files  # all hooks (ruff + pyright), as CI runs them
```

Run lint, format, and tests before committing. Ruff config (line length 100,
rules E/F/W/I/UP/B/SIM) and pyright config (standard mode) live in `pyproject.toml`.
Hooks are in `.pre-commit-config.yaml`; install them with `uvx pre-commit install`.
