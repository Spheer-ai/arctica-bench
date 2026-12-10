# AlphaEarth evaluation suite

DeepMind published the paper's 15 evaluations as one CSV of labelled points per evaluation
(EPSG:4326), with a fixed train/test split. Each label also has a **valid window**
(`valid_time_start_ms`, `valid_time_end_ms`), the period it describes. Arctica Bench gives each
sample one `year`, because the embedding datasets publish one embedding per calendar year. So
an evaluation fits only if its labels map onto one calendar year.

## Choosing the year

The year is set in `_AEFEval._year(start, end)` in `arctica_bench/benchmarks/aef_evals.py`. By
default it is **the year the valid window starts**. Two benchmarks override it. By kind of
window:

| Window in the CSV | Evaluations | Year used | Why |
| --- | --- | --- | --- |
| One calendar year (Jan 1 to Dec 31 or Jan 1) | `lcmap_lc`, `lcmap_lu`, `glance`, `africa_crop_mask`, `descals` (and `aster_ged`, not implemented) | That year (start) | The label describes exactly the year an annual embedding covers. |
| A single date: a field survey (start = end) | `lucas_lc` (Apr–Oct 2018), `canada_crops_fine`, `canada_crops_coarse` (Jun–Sep) | The survey year (start) | The survey falls inside one calendar year, and in the growing season, so the land cover or crop is there in that year's embedding. |
| A single date in a season that crosses New Year | `ethiopia_crops` (Aug 2020 to Feb 2021) | **2020 for all** (override) | All points describe the crop of the 2020/21 Meher season (June 2020 to February 2021). The 6% surveyed in January–February 2021 are of crops that grew in 2020; their survey year would pick an embedding of the following season. |
| A year centred on the survey date | `lucas_lu` (±6 months around the 2018 survey) | **The midpoint year** (override) = 2018 | The window's start falls in 2017 for 40% of points, though every survey was in 2018. Its midpoint is the survey date. |
| A year starting on the observation date | `us_trees` | The observation year (start) | The dataset's README treats the iNaturalist observation date as a single-date label, and the CSV's window starts on it. The midpoint would move the 52% of points observed after early July to the next year (into 2023 for some), a year the tree wasn't photographed in. Tree genus barely changes between years, so this matters little for the scores. |
| One month | `openet_ensemble` | Doesn't fit | See below. |
| Two consecutive years, before and after | `lcmap_lcc`, `lcmap_luc` | Doesn't fit | See below. |

The alternative is to default to the window's midpoint. It gives the same years as the table
for every benchmark except `us_trees` (52% of its points a year later), and it would make the
`lucas_lu` override unnecessary. `ethiopia_crops` needs its override either way. We kept the
start as the default because it is the observation year for `us_trees`.

Implemented: all 11 classification evaluations with a single label year, all within 2017–2022.
Each is scored by balanced accuracy (the paper's metric), accuracy and macro F1.

| Benchmark | Class | Task | Region | Years | Samples (train / test) |
| --- | --- | --- | --- | --- | ---: |
| `lcmap_lc` | `LCMAPLandCover` | Land cover, 6 classes | CONUS | 2017–2021 | 1,800 / 24,710 |
| `lcmap_lu` | `LCMAPLandUse` | Land use, 6 classes | CONUS | 2017–2021 | 1,800 / 24,713 |
| `lucas_lc` | `LUCASLandCover` | Land cover, 40 classes | EU | 2018 | 12,000 / 191,569 |
| `lucas_lu` | `LUCASLandUse` | Land use, 15 classes | EU | 2018 | 4,500 / 222,358 |
| `glance` | `GLanCE` | Land cover, 11 classes | Global | 2017–2020 | 3,300 / 31,585 |
| `africa_crop_mask` | `AfricaCropMask` | Crop / non-crop | Sub-Saharan Africa | 2019–2020 | 400 / 2,156 |
| `canada_crops_fine` | `CanadaCropsFine` | Crop type, 24 classes | Canada | 2017–2022 | 5,565 / 9,001 |
| `canada_crops_coarse` | `CanadaCropsCoarse` | Crop type, 9 classes | Canada | 2017–2022 | 2,831 / 13,248 |
| `ethiopia_crops` | `EthiopiaCrops` | Crop type, 4 classes | Ethiopia | 2020 | 574 / 1,956 |
| `us_trees` | `USTrees` | Tree genus, 39 classes | US | 2017–2022 | 11,700 / 33,682 |
| `descals` | `DescalsOilPalm` | Oil palm plantation, 3 classes | Global | 2019–2021 | 600 / 16,877 |

Not implemented, and why:

- **`lcmap_lcc`, `lcmap_luc` (land cover / land use change, binary).** Each sample compares
  a "before" year with the following "after" year, so it needs two embeddings: one per year.
  A `Benchmark` sample has one year and a head sees one embedding per pixel. These need a new
  sample type with two years. The paper concatenates each sample's before and after embeddings
  (128-d for AlphaEarth) and trains the same kNN and linear heads on that (supplement S4.1), so
  concatenation is the way to match its numbers.
- **`openet_ensemble` (evapotranspiration regression).** Each label is the ET total of one
  month, and ET swings through the year with the season. An annual embedding is the same for
  all 12 months of a year, so it can't tell which month is asked for. The paper sidesteps
  this by embedding the 12 months up to the end of each label's month, which the AEF model can
  do on demand but the published annual layers cannot. Even so, almost every baseline in the
  paper scores a negative R² on it. It is also a regression task (see below).
- **`aster_ged` (surface emissivity regression).** Its window fits (calendar year 2017), but
  it is a regression task: its label is a continuous value scored by R². All heads are
  classifiers and every benchmark is scored with classification metrics. This one is the
  first to add once there are regression heads (k-NN regressor, ridge).

Differences from the paper's protocol, to keep in mind when comparing scores:

- The paper trains on balanced draws from the train split: 1, 10 and up to 300 samples per
  class, each repeated up to 1,000 times. Arctica Bench trains once on the whole train split.
  For 8 of the 11 evaluations the train split is already balanced at the paper's maximum (300
  or 200 per class). The exceptions are `canada_crops_*` and `ethiopia_crops`
  (68–500 samples per class in `canada_crops_fine`, for example).
- The paper's kNN uses L2 distance, as `KNNHead` does, but with k = 1 and k = 3 (`KNNHead`
  defaults to k = 5). Its linear probe is a one-vs-rest least-squares classifier on ±1 targets
  without regularization (scikit-learn's `RidgeClassifier` with λ = 0), which is what
  `LinearProbeHead` fits.
- `us_trees` is CC-BY-NC (iNaturalist), and the Canada crops are under the Open Government
  Licence – Canada. The others are CC-BY-4.0.
