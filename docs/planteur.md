# PLANTEUR

[PLANTEUR](https://github.com/allenai/planteur-benchmark) is the tropical counterpart of PASTIS, released with OlmoEarth v1.3 ([paper](https://arxiv.org/abs/2611.05223), ODC-BY). It has 2,750 patches of 128 × 128 pixels at 10 m in Guadeloupe, Martinique, Guyane, Réunion, Mayotte and Saint-Martin, each with a per-pixel map of background and 7 crop types from the 2019 parcel registry. `PLANTEUR(root, download=True)` fetches only the metadata, splits and label GeoTIFFs (~25 MB) from Hugging Face, pinned to a revision. That takes a few minutes, because Hugging Face rate-limits the small files.

## Sampled pixels

As for PASTIS, `PLANTEUR(root)` draws 5,000,000 of the ~45 M labelled pixels once, with a fixed seed, and makes each a point at its pixel's centre with that pixel's class. Each patch's grid comes from its label GeoTIFF: 10 m UTM, in one of five zones. Void pixels are never drawn. All samples are from 2019.

## Splits and scoring

- Six benchmarks with the same points, each reported separately:
  - `PLANTEUR(root)` is the official spatial-block split: 1,896 train, 411 validation and 443 test patches.
  - `PLANTEUR(root, held_out=island)` is a leave-one-island-out fold from `splits/loio.json`: test on every patch of `guadeloupe`, `martinique`, `guyane`, `reunion` or `mayotte`, and train on the other territories. Saint-Martin is always in train.
- The paper's LOIO score is the mean of the five held-out results.
- The validation patches are not used.
- All six share the name `planteur`, and so one cache entry.
- Test points per benchmark, out of the 5 M: 0.8 M for the official split, and 0.25 M (Mayotte) to 1.5 M (Réunion) for the islands. The heads train on 200,000 train points (`max_train_samples`).
- Metrics: macro F1, accuracy and mIoU, over all 8 classes. As in the paper, a class absent from a test set counts as 0; PASTIS's mIoU averages over the classes present only.
- Mayotte is 99.4% background, so its fold says little. In the paper every model scores about 12.4 mIoU there.

## Differences from the paper

- The paper's linear probe trains on all train pixels and picks its learning rate on the validation patches. The heads here train on a 200,000-point sample and don't tune.
- The scores are computed on the sampled test points, not on every test pixel.

Paper linear-probe mIoU, for comparison:

| Embeddings | Official split | LOIO mean |
| --- | --- | --- |
| AlphaEarth | 27.7 | 15.8 |
| TESSERA v1 | 33.1 | — |
| TESSERA v2 | 34.2 | 18.9 |
| OlmoEarth v1.3, 128-d | 36.9 | 24.1 |
