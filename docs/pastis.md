# PASTIS

[PASTIS](https://github.com/VSainteuf/pastis-benchmark) has 2,433 patches of 128 × 128 pixels at 10 m in France, each with a per-pixel map of background and 18 crop types from the 2019 parcel registry (CC BY 4.0). `PASTIS(root, download=True)` fetches only the metadata and labels (~10 MB to download, ~130 MB on disk) out of the 29 GB archive.

## Sampled pixels

PASTIS is evaluated as a point benchmark. `PASTIS(root)` draws 5,000,000 of the ~36 M labelled pixels once, with a fixed seed, and makes each a point at its pixel's centre with that pixel's class. Each point takes the embedding pixel it falls in, without averaging. TESSERA and SpheerFM share PASTIS's 10 m UTM grid, so their pixels match the label pixels exactly. AlphaEarth's EPSG:4326 grid (about 6.6 × 10 m there) doesn't. Void pixels are never drawn. All samples are from 2019.

## Splits and scoring

- The paper's 5-fold cross-validation, by patch: each fold trains on three folds and tests on one. The validation fold is not used. `PASTIS(root).folds()` gives all five, sharing one draw and one cache entry.
- `run_folds()` pools the test predictions of all folds and scores them once, as the paper sums its confusion matrices.
- Each fold has ~1 M test points out of ~7.2 M labelled test pixels. The heads train on 200,000 of ~3 M train points (`max_train_samples`), ~1% of the labelled train pixels. Every head sees the same points.
- Metrics: macro F1, accuracy and mIoU.

## Differences from the paper

- The paper's U-TAE reads the Sentinel-2 time series; the heads here read frozen annual embeddings, one pixel at a time.
- The scores are computed on a ~1 M-pixel sample of each test fold, not on every test pixel. This keeps KNN affordable: a full fold takes it ~65 min on 4 cores. The sample still gives an unbiased estimate of accuracy and a close one of mIoU: the rarest class has ~3,000 points per test fold.
