<p align="center"><img src="docs/logo.png" alt="Arctica Bench logo: a smiling iceberg" width="200"></p>

# Arctica Bench

Benchmarking precomputed geospatial embeddings.

Arctica Bench compares precomputed embedding products, currently AlphaEarth, TESSERA, SpheerFM and OlmoEarth, on published benchmarks with lightweight prediction heads.

Inspired by [PANGAEA-Bench](https://github.com/VMarsocci/pangaea-bench) and the [Taylor Geospatial SatML Leaderboard](https://research.taylorgeospatial.org/satml-leaderboard/#/leaderboard), it extracts embeddings at labelled locations, fits a k-NN classifier, linear probe, or small MLP, and evaluates on official test splits. 

Developed with assistance from AI coding tools.

## Approach

Arctica Bench aims for two kinds of comparability:

- **With the original publications.** Where possible, we reproduce published evaluation protocols: their benchmark datasets, train/test splits, prediction heads and metrics. Deviations are documented.
- **Across embedding products.** Every embedding dataset is evaluated by the same code, with the same heads and protocols.

This brings evaluations that were published separately into one framework. For example, Arctica Bench implements the AlphaEarth paper's evaluation suite, so TESSERA, SpheerFM and OlmoEarth can be scored on the same tasks where their coverage allows. This doesn't guarantee exact reproduction of published results, since embedding versions, data availability and implementation details still differ.

How a benchmark is run:

- Embeddings are used as published: the underlying models are not run, retrained or fine-tuned.
- Embeddings are extracted at the benchmark's labelled locations; a head is trained on the training split and scored on the test split.
- There are three heads: k-nearest neighbours (k = 5), a linear probe, and an MLP with 100 hidden units. Simple heads keep the downstream learning problem small and give complementary views of the information in the embeddings.
- Only annual pixel embeddings (one vector per pixel per year) at ~10m are supported so far.

The practical question Arctica Bench should help answer: given a published embedding product, how well will it do on my downstream task?

Arctica Bench is developed by Spheer, which also makes SpheerFM, one of the models compared here. SpheerFM is so far evaluated on TreeSatAI and PASTIS.

## Benchmarks

<table>
  <thead>
    <tr><th>Source</th><th>Benchmark</th><th>Task</th><th>Type</th><th>Region</th><th>Years</th><th>Remarks</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="3"><a href="https://zenodo.org/records/6780578">TreeSatAI</a><br>(<a href="https://doi.org/10.5194/essd-15-681-2023">Ahlswede et al., 2023</a>)</td><td><code>treesatai_l1</code></td><td>Leaf type, 3 classes</td><td>Point</td><td rowspan="3">Lower Saxony, Germany</td><td rowspan="3">2011–2020</td><td rowspan="3">Years before 2017 are read as 2017.</td></tr>
    <tr><td><code>treesatai_l2</code></td><td>Tree group, 10 classes</td><td>Point</td></tr>
    <tr><td><code>treesatai_l3</code></td><td>Tree species, 20 classes</td><td>Point</td></tr>
    <tr><td rowspan="11"><a href="https://doi.org/10.5281/zenodo.16585402">AEF evaluations</a><br>(<a href="https://arxiv.org/abs/2507.22291">Brown et al., 2025</a>)</td><td><code>lcmap_lc</code></td><td>Land cover, 6 classes</td><td>Point</td><td>CONUS</td><td>2017–2021</td><td rowspan="11">See <a href="docs/alphaearth-evals.md">AlphaEarth evaluation suite</a>.</td></tr>
    <tr><td><code>lcmap_lu</code></td><td>Land use, 6 classes</td><td>Point</td><td>CONUS</td><td>2017–2021</td></tr>
    <tr><td><code>lucas_lc</code></td><td>Land cover, 40 classes</td><td>Point</td><td>EU</td><td>2018</td></tr>
    <tr><td><code>lucas_lu</code></td><td>Land use, 15 classes</td><td>Point</td><td>EU</td><td>2018</td></tr>
    <tr><td><code>glance</code></td><td>Land cover, 11 classes</td><td>Point</td><td>Global</td><td>2017–2020</td></tr>
    <tr><td><code>africa_crop_mask</code></td><td>Crop or not, 2 classes</td><td>Point</td><td>Sub-Saharan Africa</td><td>2019–2020</td></tr>
    <tr><td><code>canada_crops_fine</code></td><td>Crop type, 24 classes</td><td>Point</td><td>Canada</td><td>2017–2022</td></tr>
    <tr><td><code>canada_crops_coarse</code></td><td>Crop type, 9 classes</td><td>Point</td><td>Canada</td><td>2017–2022</td></tr>
    <tr><td><code>ethiopia_crops</code></td><td>Crop type, 4 classes</td><td>Point</td><td>Ethiopia</td><td>2020</td></tr>
    <tr><td><code>us_trees</code></td><td>Tree genus, 39 classes</td><td>Point</td><td>US</td><td>2017–2022</td></tr>
    <tr><td><code>descals</code></td><td>Oil palm plantation, 3 classes</td><td>Point</td><td>Global</td><td>2019–2021</td></tr>
    <tr><td><a href="https://github.com/VSainteuf/pastis-benchmark">PASTIS</a><br>(<a href="https://arxiv.org/abs/2107.07933">Sainte Fare Garnot &amp; Landrieu, 2021</a>)</td><td><code>pastis</code></td><td>Crop type, 19 classes</td><td>Point (sampled pixels)</td><td>France</td><td>2019</td><td>5 M sampled label pixels, scored on ~1 M per test fold; 5-fold CV. See <a href="docs/pastis.md">PASTIS</a>.</td></tr>
    <tr><td><a href="https://github.com/allenai/planteur-benchmark">PLANTEUR</a><br>(<a href="https://arxiv.org/abs/2611.05223">Ai2, 2026</a>)</td><td><code>planteur</code></td><td>Crop type, 8 classes</td><td>Point (sampled pixels)</td><td>French overseas territories</td><td>2019</td><td>5 M sampled label pixels; official split and 5 leave-one-island-out folds. See <a href="docs/planteur.md">PLANTEUR</a>.</td></tr>
  </tbody>
</table>

All benchmarks are point benchmarks: one label per location. PASTIS's and PLANTEUR's per-pixel label maps are sampled as points. PASTIS is cross-validated as in the paper: its patches are split into five folds, each fold is tested once with heads trained on three others, and the pooled test predictions are scored. PLANTEUR is scored on its official split and on five leave-one-island-out folds, each a separate result: one island is held out for testing and the heads train on the other territories.

The AEF suite includes 11 of the 15 evaluations in [Brown et al. (2025)](https://arxiv.org/abs/2507.22291). See [AlphaEarth evaluation suite](docs/alphaearth-evals.md) for year selection, exclusions, and protocol deviations.

## Embedding models

| Model | Source | Citation | Remarks |
| --- | --- | --- | --- |
| AlphaEarth | [source.coop](https://source.coop/tge-labs/aef-mosaic) | [Brown et al., 2025](https://arxiv.org/abs/2507.22291) | 64 dimensions, 10 m pixels, 2017 to 2025. |
| TESSERA v1.0 | [source.coop](https://source.coop/tessera/tessera/zarr/v1) | [Feng et al., 2025](https://arxiv.org/abs/2506.20380) | 128 dimensions, 10 m pixels, 2017 to 2025. |
| SpheerFM | [Hugging Face](https://huggingface.co/datasets/spheer/spheer-fm-embeddings) | [Spheer, 2026](https://spheer.ai/en/resources/artikelen/introductie-van-onze-nieuwste-foundation-model-albatross) | 100 dimensions, 10 m pixels, 2017 to 2020. Europe only (the Netherlands and the TreeSatAI and PASTIS areas). Gated, CC-BY-NC-SA-4.0. |
| OlmoEarth v1.3 | [source.coop](https://source.coop/olmoearth/olmoearth-v1-3-embeddings) | [OlmoEarth team, 2026](https://allenai.org/papers/olmoearth-v1-3) | 128 dimensions, 10 m pixels, 2017 to 2025. OlmoEarth Artifact License. |
| OlmoEarth v1.3 (64-d) | [source.coop](https://source.coop/olmoearth/olmoearth-v1-3-embeddings) | [OlmoEarth team, 2026](https://allenai.org/papers/olmoearth-v1-3) | The first 64 of the 128 dimensions (Matryoshka), read on their own. |
| TESSERA v2 | | | Planned. |


## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.png">
  <img src="docs/results-light.png" alt="Dot plot of macro F1 per benchmark for each embedding dataset, in one panel per head (KNN, linear probe, MLP). The table below has every score.">
</picture>

<!-- results:start -->

<!-- Generated by scripts/update_results.py from results/results.json; do not edit by hand. -->

Test-split scores of each head trained on frozen embeddings. The best score in each row is bold, and – means not run. Each benchmark shows one metric, macro F1 where it reports it; every metric is in `results/results.json`, including balanced accuracy, the AlphaEarth paper's metric, for its evaluations and mIoU for PASTIS and PLANTEUR. Samples an embedding dataset has no embedding for are left out of training and scoring.

⚠️ marks a score that isn't a fair comparison with the rest of its row: a smoke test on a fraction of the samples, or embeddings missing for more than 10% of the samples. The line under the benchmark says which, and folds away `run()`'s report of the samples without embeddings.

<table>
  <thead>
    <tr><th>Benchmark</th><th>Metric</th><th>Head</th><th>AlphaEarth</th><th>TESSERA v1.0</th><th>SpheerFM</th><th>OlmoEarth v1.3</th><th>OlmoEarth v1.3 (64-d)</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="3">PLANTEUR, official split</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.414</td><td align="right">0.418</td><td align="right">–</td><td align="right"><b>0.453</b></td><td align="right">0.439</td></tr>
    <tr><td>Linear probe</td><td align="right">0.274</td><td align="right">0.271</td><td align="right">–</td><td align="right"><b>0.339</b></td><td align="right">0.306</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.418</td><td align="right">0.425</td><td align="right">–</td><td align="right">0.456</td><td align="right"><b>0.463</b></td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 14,242 / 1,003,631 (1.42%) pixels of this benchmark, affecting 14,242 / 1,003,631 (1.42%) samples (14,242 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                          14,242 / 1,003,631 (1.42%)     14,242 14,242 / 1,003,631 (1.42%)
  train                           4,183 / 200,000 (2.09%)      4,183    4,183 / 200,000 (2.09%)
    background                    3,895 / 160,017 (2.43%)      3,895    3,895 / 160,017 (2.43%)
    meadow                            92 / 13,916 (0.66%)         92        92 / 13,916 (0.66%)
    fruits, vegetables, flowers         29 / 1,965 (1.48%)         29         29 / 1,965 (1.48%)
    orchard                             4 / 1,783 (0.22%)          4          4 / 1,783 (0.22%)
    sugarcane                        139 / 17,433 (0.80%)        139       139 / 17,433 (0.80%)
    banana                             12 / 4,182 (0.29%)         12         12 / 4,182 (0.29%)
    pineapple                            10 / 323 (3.10%)         10           10 / 323 (3.10%)
    tropical tuber                        2 / 381 (0.52%)          2            2 / 381 (0.52%)
  test                           10,059 / 803,631 (1.25%)     10,059   10,059 / 803,631 (1.25%)
    background                   10,043 / 646,742 (1.55%)     10,043   10,043 / 646,742 (1.55%)
    banana                             16 / 3,221 (0.50%)         16         16 / 3,221 (0.50%)</pre></details></td></tr>
    <tr><td rowspan="3">PLANTEUR, Guadeloupe held out</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.336</td><td align="right">0.346</td><td align="right">–</td><td align="right"><b>0.357</b></td><td align="right">0.353</td></tr>
    <tr><td>Linear probe</td><td align="right">0.213</td><td align="right">0.233</td><td align="right">–</td><td align="right"><b>0.324</b></td><td align="right">0.304</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.359</td><td align="right">0.337</td><td align="right">–</td><td align="right"><b>0.377</b></td><td align="right">0.366</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: AlphaEarth, TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: alphaearth has no valid embedding for 1 / 1,538,246 (0.00%) pixels of this benchmark, affecting 1 / 1,538,246 (0.00%) samples (1 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                               1 / 1,538,246 (0.00%)          1      1 / 1,538,246 (0.00%)
  train                               1 / 200,000 (0.00%)          1        1 / 200,000 (0.00%)
    background                        1 / 160,188 (0.00%)          1        1 / 160,188 (0.00%)
  test                              0 / 1,338,246 (0.00%)          0      0 / 1,338,246 (0.00%)
—
MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 22,145 / 1,538,246 (1.44%) pixels of this benchmark, affecting 22,145 / 1,538,246 (1.44%) samples (22,145 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                          22,145 / 1,538,246 (1.44%)     22,145 22,145 / 1,538,246 (1.44%)
  train                           4,146 / 200,000 (2.07%)      4,146    4,146 / 200,000 (2.07%)
    background                    3,874 / 160,188 (2.42%)      3,874    3,874 / 160,188 (2.42%)
    meadow                            72 / 16,375 (0.44%)         72        72 / 16,375 (0.44%)
    fruits, vegetables, flowers         41 / 1,851 (2.22%)         41         41 / 1,851 (2.22%)
    orchard                            12 / 2,046 (0.59%)         12         12 / 2,046 (0.59%)
    sugarcane                        118 / 15,260 (0.77%)        118       118 / 15,260 (0.77%)
    banana                             21 / 3,815 (0.55%)         21         21 / 3,815 (0.55%)
    pineapple                             8 / 282 (2.84%)          8            8 / 282 (2.84%)
  test                         17,999 / 1,338,246 (1.34%)     17,999 17,999 / 1,338,246 (1.34%)
    background                 17,351 / 1,088,777 (1.59%)     17,351 17,351 / 1,088,777 (1.59%)
    meadow                           238 / 68,507 (0.35%)        238       238 / 68,507 (0.35%)
    fruits, vegetables, flowers         4 / 13,908 (0.03%)          4         4 / 13,908 (0.03%)
    orchard                             2 / 3,914 (0.05%)          2          2 / 3,914 (0.05%)
    sugarcane                       398 / 139,605 (0.29%)        398      398 / 139,605 (0.29%)
    tropical tuber                      6 / 2,705 (0.22%)          6          6 / 2,705 (0.22%)</pre></details></td></tr>
    <tr><td rowspan="3">PLANTEUR, Martinique held out</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.331</td><td align="right">0.337</td><td align="right">–</td><td align="right"><b>0.371</b></td><td align="right">0.364</td></tr>
    <tr><td>Linear probe</td><td align="right">0.200</td><td align="right">0.234</td><td align="right">–</td><td align="right"><b>0.255</b></td><td align="right">0.227</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.350</td><td align="right">0.345</td><td align="right">–</td><td align="right"><b>0.404</b></td><td align="right">0.371</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 14,197 / 1,201,813 (1.18%) pixels of this benchmark, affecting 14,197 / 1,201,813 (1.18%) samples (14,197 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                          14,197 / 1,201,813 (1.18%)     14,197 14,197 / 1,201,813 (1.18%)
  train                           4,086 / 200,000 (2.04%)      4,086    4,086 / 200,000 (2.04%)
    background                    3,834 / 160,716 (2.39%)      3,834    3,834 / 160,716 (2.39%)
    meadow                            85 / 15,235 (0.56%)         85        85 / 15,235 (0.56%)
    fruits, vegetables, flowers         19 / 1,745 (1.09%)         19         19 / 1,745 (1.09%)
    orchard                             4 / 1,642 (0.24%)          4          4 / 1,642 (0.24%)
    sugarcane                        119 / 18,668 (0.64%)        119       119 / 18,668 (0.64%)
    banana                             18 / 1,398 (1.29%)         18         18 / 1,398 (1.29%)
    pineapple                             7 / 353 (1.98%)          7            7 / 353 (1.98%)
  test                         10,111 / 1,001,813 (1.01%)     10,111 10,111 / 1,001,813 (1.01%)
    background                    9,924 / 815,310 (1.22%)      9,924    9,924 / 815,310 (1.22%)
    fruits, vegetables, flowers       187 / 11,841 (1.58%)        187       187 / 11,841 (1.58%)</pre></details></td></tr>
    <tr><td rowspan="3">PLANTEUR, Guyane held out</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.122</td><td align="right">0.143</td><td align="right">–</td><td align="right"><b>0.162</b></td><td align="right">0.144</td></tr>
    <tr><td>Linear probe</td><td align="right">0.116</td><td align="right">0.130</td><td align="right">–</td><td align="right"><b>0.151</b></td><td align="right">0.142</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.127</td><td align="right"><b>0.148</b></td><td align="right">–</td><td align="right">0.118</td><td align="right">0.137</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: AlphaEarth, TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: alphaearth has no valid embedding for 5 / 1,120,190 (0.00%) pixels of this benchmark, affecting 5 / 1,120,190 (0.00%) samples (5 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                               5 / 1,120,190 (0.00%)          5      5 / 1,120,190 (0.00%)
  train                               5 / 200,000 (0.00%)          5        5 / 200,000 (0.00%)
    background                        5 / 160,394 (0.00%)          5        5 / 160,394 (0.00%)
  test                                0 / 920,190 (0.00%)          0        0 / 920,190 (0.00%)
—
MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 5,397 / 1,120,190 (0.48%) pixels of this benchmark, affecting 5,397 / 1,120,190 (0.48%) samples (5,397 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                           5,397 / 1,120,190 (0.48%)      5,397  5,397 / 1,120,190 (0.48%)
  train                           5,028 / 200,000 (2.51%)      5,028    5,028 / 200,000 (2.51%)
    background                    4,752 / 160,394 (2.96%)      4,752    4,752 / 160,394 (2.96%)
    meadow                            73 / 11,002 (0.66%)         73        73 / 11,002 (0.66%)
    fruits, vegetables, flowers         32 / 2,175 (1.47%)         32         32 / 2,175 (1.47%)
    orchard                               5 / 944 (0.53%)          5            5 / 944 (0.53%)
    sugarcane                        138 / 20,550 (0.67%)        138       138 / 20,550 (0.67%)
    banana                             18 / 4,296 (0.42%)         18         18 / 4,296 (0.42%)
    pineapple                            10 / 348 (2.87%)         10           10 / 348 (2.87%)
  test                              369 / 920,190 (0.04%)        369      369 / 920,190 (0.04%)
    background                      369 / 760,094 (0.05%)        369      369 / 760,094 (0.05%)</pre></details></td></tr>
    <tr><td rowspan="3">PLANTEUR, Réunion held out</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.107</td><td align="right"><b>0.260</b></td><td align="right">–</td><td align="right">0.227</td><td align="right">0.204</td></tr>
    <tr><td>Linear probe</td><td align="right">0.118</td><td align="right">0.225</td><td align="right">–</td><td align="right">0.233</td><td align="right"><b>0.245</b></td></tr>
    <tr><td>MLP (100)</td><td align="right">0.109</td><td align="right"><b>0.238</b></td><td align="right">–</td><td align="right">0.150</td><td align="right">0.192</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: AlphaEarth, TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: alphaearth has no valid embedding for 5 / 1,675,408 (0.00%) pixels of this benchmark, affecting 5 / 1,675,408 (0.00%) samples (5 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                               5 / 1,675,408 (0.00%)          5      5 / 1,675,408 (0.00%)
  train                               5 / 200,000 (0.00%)          5        5 / 200,000 (0.00%)
    background                        5 / 166,810 (0.00%)          5        5 / 166,810 (0.00%)
  test                              0 / 1,475,408 (0.00%)          0      0 / 1,475,408 (0.00%)
—
MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 49,224 / 1,675,408 (2.94%) pixels of this benchmark, affecting 49,224 / 1,675,408 (2.94%) samples (49,224 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                          49,224 / 1,675,408 (2.94%)     49,224 49,224 / 1,675,408 (2.94%)
  train                           2,838 / 200,000 (1.42%)      2,838    2,838 / 200,000 (1.42%)
    background                    2,733 / 166,810 (1.64%)      2,733    2,733 / 166,810 (1.64%)
    meadow                            77 / 14,279 (0.54%)         77        77 / 14,279 (0.54%)
    fruits, vegetables, flowers          8 / 1,577 (0.51%)          8          8 / 1,577 (0.51%)
    sugarcane                         20 / 10,418 (0.19%)         20        20 / 10,418 (0.19%)
  test                         46,386 / 1,475,408 (3.14%)     46,386 46,386 / 1,475,408 (3.14%)
    background                 42,886 / 1,101,282 (3.89%)     42,886 42,886 / 1,101,282 (3.89%)
    meadow                           492 / 99,287 (0.50%)        492       492 / 99,287 (0.50%)
    fruits, vegetables, flowers       368 / 17,973 (2.05%)        368       368 / 17,973 (2.05%)
    orchard                          115 / 11,675 (0.99%)        115       115 / 11,675 (0.99%)
    sugarcane                     2,058 / 235,761 (0.87%)      2,058    2,058 / 235,761 (0.87%)
    banana                            299 / 4,338 (6.89%)        299        299 / 4,338 (6.89%)
    pineapple                         168 / 4,566 (3.68%)        168        168 / 4,566 (3.68%)</pre></details></td></tr>
    <tr><td rowspan="3">PLANTEUR, Mayotte held out</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.121</td><td align="right">0.126</td><td align="right">–</td><td align="right">0.125</td><td align="right"><b>0.129</b></td></tr>
    <tr><td>Linear probe</td><td align="right">0.125</td><td align="right"><b>0.127</b></td><td align="right">–</td><td align="right">0.125</td><td align="right">0.125</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.125</td><td align="right">0.129</td><td align="right">–</td><td align="right"><b>0.140</b></td><td align="right">0.124</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: AlphaEarth, TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: alphaearth has no valid embedding for 48 / 453,412 (0.01%) pixels of this benchmark, affecting 48 / 453,412 (0.01%) samples (48 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                48 / 453,412 (0.01%)         48       48 / 453,412 (0.01%)
  train                               0 / 200,000 (0.00%)          0        0 / 200,000 (0.00%)
  test                               48 / 253,412 (0.02%)         48       48 / 253,412 (0.02%)
    background                       48 / 251,907 (0.02%)         48       48 / 251,907 (0.02%)
—
MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 12,664 / 453,412 (2.79%) pixels of this benchmark, affecting 12,664 / 453,412 (2.79%) samples (12,664 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                            12,664 / 453,412 (2.79%)     12,664   12,664 / 453,412 (2.79%)
  train                           3,374 / 200,000 (1.69%)      3,374    3,374 / 200,000 (1.69%)
    background                    3,234 / 159,516 (2.03%)      3,234    3,234 / 159,516 (2.03%)
    meadow                            58 / 15,165 (0.38%)         58        58 / 15,165 (0.38%)
    fruits, vegetables, flowers         11 / 1,943 (0.57%)         11         11 / 1,943 (0.57%)
    orchard                             1 / 1,652 (0.06%)          1          1 / 1,652 (0.06%)
    sugarcane                         58 / 17,642 (0.33%)         58        58 / 17,642 (0.33%)
    banana                              8 / 3,476 (0.23%)          8          8 / 3,476 (0.23%)
    pineapple                             4 / 302 (1.32%)          4            4 / 302 (1.32%)
  test                            9,290 / 253,412 (3.67%)      9,290    9,290 / 253,412 (3.67%)
    background                    9,263 / 251,907 (3.68%)      9,263    9,263 / 251,907 (3.68%)
    banana                               27 / 899 (3.00%)         27           27 / 899 (3.00%)</pre></details></td></tr>
    <tr><td rowspan="3">TreeSatAI L2</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.682</td><td align="right">0.722</td><td align="right"><b>0.776</b></td><td align="right">0.725</td><td align="right">0.697</td></tr>
    <tr><td>Linear probe</td><td align="right">0.564</td><td align="right">0.703</td><td align="right">0.709</td><td align="right"><b>0.710</b></td><td align="right">0.606</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.733</td><td align="right">0.755</td><td align="right">0.790</td><td align="right"><b>0.801</b></td><td align="right">0.784</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 19 / 50,381 (0.04%) pixels of this benchmark, affecting 19 / 50,381 (0.04%) samples (19 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                 19 / 50,381 (0.04%)         19        19 / 50,381 (0.04%)
  train                               17 / 45,337 (0.04%)         17        17 / 45,337 (0.04%)
    cleared                             1 / 3,701 (0.03%)          1          1 / 3,701 (0.03%)
    long-lived deciduous                5 / 5,383 (0.09%)          5          5 / 5,383 (0.09%)
    oak                                 1 / 7,133 (0.01%)          1          1 / 7,133 (0.01%)
    pine                                9 / 6,753 (0.13%)          9          9 / 6,753 (0.13%)
    short-lived deciduous               1 / 5,239 (0.02%)          1          1 / 5,239 (0.02%)
  test                                  2 / 5,044 (0.04%)          2          2 / 5,044 (0.04%)
    pine                                  2 / 759 (0.26%)          2            2 / 759 (0.26%)</pre></details></td></tr>
    <tr><td rowspan="3">Africa crop mask</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.624</td><td align="right">0.620 ⚠️</td><td align="right">–</td><td align="right">0.721</td><td align="right"><b>0.727</b></td></tr>
    <tr><td>Linear probe</td><td align="right">0.682</td><td align="right">0.619 ⚠️</td><td align="right">–</td><td align="right">0.745</td><td align="right"><b>0.749</b></td></tr>
    <tr><td>MLP (100)</td><td align="right">0.697</td><td align="right">0.683 ⚠️</td><td align="right">–</td><td align="right">0.758</td><td align="right"><b>0.760</b></td></tr>
    <tr><td colspan="8">⚠️ <b>TESSERA v1.0</b>: no embedding for 40% of the samples, so scored on the rest only.<br><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 1,035 / 2,556 (40.49%) pixels of this benchmark, affecting 1,035 / 2,556 (40.49%) samples (1,035 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                              1,035 / 2,556 (40.49%)      1,035     1,035 / 2,556 (40.49%)
  train                                129 / 400 (32.25%)        129         129 / 400 (32.25%)
    not_crop                            77 / 200 (38.50%)         77          77 / 200 (38.50%)
    crop                                52 / 200 (26.00%)         52          52 / 200 (26.00%)
  test                               906 / 2,156 (42.02%)        906       906 / 2,156 (42.02%)
    not_crop                         873 / 2,038 (42.84%)        873       873 / 2,038 (42.84%)
    crop                                33 / 118 (27.97%)         33          33 / 118 (27.97%)</pre></details></td></tr>
    <tr><td rowspan="3">TreeSatAI L1</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.840</td><td align="right">0.857</td><td align="right">0.871</td><td align="right"><b>0.892</b></td><td align="right">0.889</td></tr>
    <tr><td>Linear probe</td><td align="right">0.820</td><td align="right">0.849</td><td align="right">0.858</td><td align="right"><b>0.885</b></td><td align="right">0.867</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.855</td><td align="right">0.847</td><td align="right">0.855</td><td align="right"><b>0.891</b></td><td align="right">0.885</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 19 / 50,381 (0.04%) pixels of this benchmark, affecting 19 / 50,381 (0.04%) samples (19 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                 19 / 50,381 (0.04%)         19        19 / 50,381 (0.04%)
  train                               17 / 45,337 (0.04%)         17        17 / 45,337 (0.04%)
    broadleaf                          7 / 23,575 (0.03%)          7         7 / 23,575 (0.03%)
    cleared                             1 / 3,701 (0.03%)          1          1 / 3,701 (0.03%)
    needleleaf                         9 / 18,061 (0.05%)          9         9 / 18,061 (0.05%)
  test                                  2 / 5,044 (0.04%)          2          2 / 5,044 (0.04%)
    needleleaf                          2 / 2,017 (0.10%)          2          2 / 2,017 (0.10%)</pre></details></td></tr>
    <tr><td rowspan="3">LUCAS land cover</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.258</td><td align="right">0.290</td><td align="right">–</td><td align="right"><b>0.319</b></td><td align="right">0.310</td></tr>
    <tr><td>Linear probe</td><td align="right">0.238</td><td align="right">0.271</td><td align="right">–</td><td align="right"><b>0.321</b></td><td align="right">0.275</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.285</td><td align="right">0.277</td><td align="right">–</td><td align="right">0.317</td><td align="right"><b>0.325</b></td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 439 / 203,569 (0.22%) pixels of this benchmark, affecting 439 / 203,569 (0.22%) samples (439 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                               439 / 203,569 (0.22%)        439      439 / 203,569 (0.22%)
  train                               24 / 12,000 (0.20%)         24        24 / 12,000 (0.20%)
    other_leguminous_and_mixtures_for_fodder            2 / 300 (0.67%)          2            2 / 300 (0.67%)
    shrubland_without_tree_cover            2 / 300 (0.67%)          2            2 / 300 (0.67%)
    grassland_without_tree/shrub_cover            2 / 300 (0.67%)          2            2 / 300 (0.67%)
    non_built-up_area_features            1 / 300 (0.33%)          1            1 / 300 (0.33%)
    pine_dominated_coniferous_woodland            3 / 300 (1.00%)          3            3 / 300 (1.00%)
    other_mixed_woodland                  2 / 300 (0.67%)          2            2 / 300 (0.67%)
    shrubland_with_sparse_tree_cover            1 / 300 (0.33%)          1            1 / 300 (0.33%)
    sugar_beet                            1 / 300 (0.33%)          1            1 / 300 (0.33%)
    temporary_grasslands                  2 / 300 (0.67%)          2            2 / 300 (0.67%)
    non_built-up_linear_features            1 / 300 (0.33%)          1            1 / 300 (0.33%)
    buildings_with_1_to_3_floors            1 / 300 (0.33%)          1            1 / 300 (0.33%)
    other_coniferous_woodland             1 / 300 (0.33%)          1            1 / 300 (0.33%)
    olive_groves                          1 / 300 (0.33%)          1            1 / 300 (0.33%)
    other_artificial_areas                2 / 300 (0.67%)          2            2 / 300 (0.67%)
    peatbogs                              2 / 300 (0.67%)          2            2 / 300 (0.67%)
  test                              415 / 191,569 (0.22%)        415      415 / 191,569 (0.22%)
    other_bare_soil                     3 / 4,538 (0.07%)          3          3 / 4,538 (0.07%)
    common_wheat                       8 / 11,149 (0.07%)          8         8 / 11,149 (0.07%)
    other_leguminous_and_mixtures_for_fodder            3 / 797 (0.38%)          3            3 / 797 (0.38%)
    shrubland_without_tree_cover         28 / 5,883 (0.48%)         28         28 / 5,883 (0.48%)
    broadleaved_woodland              50 / 34,253 (0.15%)         50        50 / 34,253 (0.15%)
    grassland_without_tree/shrub_cover        64 / 42,460 (0.15%)         64        64 / 42,460 (0.15%)
    spruce_dominated_coniferous_woodland         17 / 4,587 (0.37%)         17         17 / 4,587 (0.37%)
    oats                                2 / 1,501 (0.13%)          2          2 / 1,501 (0.13%)
    lucerne                             1 / 1,520 (0.07%)          1          1 / 1,520 (0.07%)
    inland_marshes                        2 / 563 (0.36%)          2            2 / 563 (0.36%)
    non_built-up_area_features         14 / 3,117 (0.45%)         14         14 / 3,117 (0.45%)
    pine_dominated_coniferous_woodland         79 / 9,321 (0.85%)         79         79 / 9,321 (0.85%)
    pine_dominated_mixed_woodland         25 / 3,883 (0.64%)         25         25 / 3,883 (0.64%)
    other_mixed_woodland               10 / 3,112 (0.32%)         10         10 / 3,112 (0.32%)
    maize                               2 / 7,076 (0.03%)          2          2 / 7,076 (0.03%)
    grassland_with_sparse_tree/shrub_cover         17 / 6,984 (0.24%)         17         17 / 6,984 (0.24%)
    spontaneously_vegetated_surfaces          6 / 8,250 (0.07%)          6          6 / 8,250 (0.07%)
    shrubland_with_sparse_tree_cover         12 / 4,821 (0.25%)         12         12 / 4,821 (0.25%)
    barley                             12 / 6,647 (0.18%)         12         12 / 6,647 (0.18%)
    temporary_grasslands                5 / 3,576 (0.14%)          5          5 / 3,576 (0.14%)
    spruce_dominated_mixed_woodland         15 / 3,408 (0.44%)         15         15 / 3,408 (0.44%)
    potatoes                              2 / 593 (0.34%)          2            2 / 593 (0.34%)
    arable_land_(only_pi)               3 / 1,523 (0.20%)          3          3 / 1,523 (0.20%)
    non_built-up_linear_features         17 / 5,877 (0.29%)         17         17 / 5,877 (0.29%)
    buildings_with_1_to_3_floors         10 / 3,629 (0.28%)         10         10 / 3,629 (0.28%)
    rye                                 1 / 1,148 (0.09%)          1          1 / 1,148 (0.09%)
    other_coniferous_woodland           5 / 1,066 (0.47%)          5          5 / 1,066 (0.47%)
    durum_wheat                         1 / 1,837 (0.05%)          1          1 / 1,837 (0.05%)
    other_artificial_areas                1 / 338 (0.30%)          1            1 / 338 (0.30%)</pre></details></td></tr>
    <tr><td rowspan="3">PASTIS</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.546</td><td align="right">0.648</td><td align="right">0.591</td><td align="right"><b>0.664</b></td><td align="right">0.643</td></tr>
    <tr><td>Linear probe</td><td align="right">0.285</td><td align="right">0.433</td><td align="right">0.327</td><td align="right"><b>0.512</b></td><td align="right">0.366</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.634</td><td align="right">0.700</td><td align="right">0.678</td><td align="right"><b>0.722</b></td><td align="right">0.706</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 102 / 1,189,213 (0.01%) pixels of this benchmark, affecting 102 / 1,189,213 (0.01%) samples (102 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                             102 / 1,189,213 (0.01%)        102    102 / 1,189,213 (0.01%)
  train                              99 / 200,000 (0.05%)         99       99 / 200,000 (0.05%)
    background                        99 / 88,748 (0.11%)         99        99 / 88,748 (0.11%)
  test                                3 / 989,213 (0.00%)          3        3 / 989,213 (0.00%)
    background                        3 / 438,850 (0.00%)          3        3 / 438,850 (0.00%)</pre></details></td></tr>
    <tr><td rowspan="3">US tree genera</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.156</td><td align="right">0.119</td><td align="right">–</td><td align="right"><b>0.159</b></td><td align="right">0.155</td></tr>
    <tr><td>Linear probe</td><td align="right">0.151</td><td align="right">0.142</td><td align="right">–</td><td align="right"><b>0.169</b></td><td align="right">0.148</td></tr>
    <tr><td>MLP (100)</td><td align="right"><b>0.182</b></td><td align="right">0.139</td><td align="right">–</td><td align="right">0.168</td><td align="right">0.179</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: AlphaEarth, TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: alphaearth has no valid embedding for 3 / 45,382 (0.01%) pixels of this benchmark, affecting 3 / 45,382 (0.01%) samples (3 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                  3 / 45,382 (0.01%)          3         3 / 45,382 (0.01%)
  train                                1 / 11,700 (0.01%)          1         1 / 11,700 (0.01%)
    morus                                 1 / 300 (0.33%)          1            1 / 300 (0.33%)
  test                                 2 / 33,682 (0.01%)          2         2 / 33,682 (0.01%)
    morus                                 2 / 387 (0.52%)          2            2 / 387 (0.52%)
—
MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 734 / 45,382 (1.62%) pixels of this benchmark, affecting 734 / 45,382 (1.62%) samples (734 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                734 / 45,382 (1.62%)        734       734 / 45,382 (1.62%)
  train                              205 / 11,700 (1.75%)        205       205 / 11,700 (1.75%)
    abies                                 1 / 300 (0.33%)          1            1 / 300 (0.33%)
    acer                                  2 / 300 (0.67%)          2            2 / 300 (0.67%)
    aesculus                              1 / 300 (0.33%)          1            1 / 300 (0.33%)
    ailanthus                             6 / 300 (2.00%)          6            6 / 300 (2.00%)
    alnus                               33 / 300 (11.00%)         33          33 / 300 (11.00%)
    amelanchier                           8 / 300 (2.67%)          8            8 / 300 (2.67%)
    betula                               10 / 300 (3.33%)         10           10 / 300 (3.33%)
    cercis                                3 / 300 (1.00%)          3            3 / 300 (1.00%)
    cornus                               11 / 300 (3.67%)         11           11 / 300 (3.67%)
    elaeagnus                             2 / 300 (0.67%)          2            2 / 300 (0.67%)
    fagus                                 3 / 300 (1.00%)          3            3 / 300 (1.00%)
    gleditsia                             1 / 300 (0.33%)          1            1 / 300 (0.33%)
    ilex                                  1 / 300 (0.33%)          1            1 / 300 (0.33%)
    juniperus                             4 / 300 (1.33%)          4            4 / 300 (1.33%)
    liquidambar                           2 / 300 (0.67%)          2            2 / 300 (0.67%)
    liriodendron                          1 / 300 (0.33%)          1            1 / 300 (0.33%)
    morus                                 9 / 300 (3.00%)          9            9 / 300 (3.00%)
    picea                                26 / 300 (8.67%)         26           26 / 300 (8.67%)
    pinus                                 1 / 300 (0.33%)          1            1 / 300 (0.33%)
    populus                              11 / 300 (3.67%)         11           11 / 300 (3.67%)
    prosopis                              5 / 300 (1.67%)          5            5 / 300 (1.67%)
    prunus                                7 / 300 (2.33%)          7            7 / 300 (2.33%)
    pseudotsuga                           2 / 300 (0.67%)          2            2 / 300 (0.67%)
    quercus                               1 / 300 (0.33%)          1            1 / 300 (0.33%)
    sabal                                 9 / 300 (3.00%)          9            9 / 300 (3.00%)
    salix                                27 / 300 (9.00%)         27           27 / 300 (9.00%)
    sassafras                             1 / 300 (0.33%)          1            1 / 300 (0.33%)
    taxodium                              1 / 300 (0.33%)          1            1 / 300 (0.33%)
    thuja                                 6 / 300 (2.00%)          6            6 / 300 (2.00%)
    tsuga                                10 / 300 (3.33%)         10           10 / 300 (3.33%)
  test                               529 / 33,682 (1.57%)        529       529 / 33,682 (1.57%)
    abies                                 8 / 827 (0.97%)          8            8 / 827 (0.97%)
    acer                                8 / 1,296 (0.62%)          8          8 / 1,296 (0.62%)
    aesculus                              2 / 665 (0.30%)          2            2 / 665 (0.30%)
    ailanthus                             3 / 857 (0.35%)          3            3 / 857 (0.35%)
    alnus                               27 / 220 (12.27%)         27          27 / 220 (12.27%)
    amelanchier                           2 / 203 (0.99%)          2            2 / 203 (0.99%)
    asimina                               1 / 614 (0.16%)          1            1 / 614 (0.16%)
    betula                               27 / 917 (2.94%)         27           27 / 917 (2.94%)
    cercis                              1 / 1,296 (0.08%)          1          1 / 1,296 (0.08%)
    cornus                             62 / 1,296 (4.78%)         62         62 / 1,296 (4.78%)
    diospyros                             6 / 934 (0.64%)          6            6 / 934 (0.64%)
    elaeagnus                          13 / 1,296 (1.00%)         13         13 / 1,296 (1.00%)
    fagus                               3 / 1,187 (0.25%)          3          3 / 1,187 (0.25%)
    gleditsia                             1 / 353 (0.28%)          1            1 / 353 (0.28%)
    ilex                               11 / 1,296 (0.85%)         11         11 / 1,296 (0.85%)
    juglans                               3 / 620 (0.48%)          3            3 / 620 (0.48%)
    juniperus                          26 / 1,296 (2.01%)         26         26 / 1,296 (2.01%)
    liquidambar                         3 / 1,296 (0.23%)          3          3 / 1,296 (0.23%)
    liriodendron                        6 / 1,173 (0.51%)          6          6 / 1,173 (0.51%)
    magnolia                              4 / 874 (0.46%)          4            4 / 874 (0.46%)
    morus                                14 / 387 (3.62%)         14           14 / 387 (3.62%)
    picea                               66 / 621 (10.63%)         66          66 / 621 (10.63%)
    pinus                              16 / 1,296 (1.23%)         16         16 / 1,296 (1.23%)
    populus                            12 / 1,296 (0.93%)         12         12 / 1,296 (0.93%)
    prosopis                           16 / 1,057 (1.51%)         16         16 / 1,057 (1.51%)
    prunus                             14 / 1,296 (1.08%)         14         14 / 1,296 (1.08%)
    pseudotsuga                           4 / 602 (0.66%)          4            4 / 602 (0.66%)
    quercus                             6 / 1,296 (0.46%)          6          6 / 1,296 (0.46%)
    sabal                                 8 / 272 (2.94%)          8            8 / 272 (2.94%)
    salix                                73 / 957 (7.63%)         73           73 / 957 (7.63%)
    sassafras                          13 / 1,006 (1.29%)         13         13 / 1,006 (1.29%)
    taxodium                              2 / 271 (0.74%)          2            2 / 271 (0.74%)
    thuja                                13 / 474 (2.74%)         13           13 / 474 (2.74%)
    triadica                              3 / 300 (1.00%)          3            3 / 300 (1.00%)
    tsuga                              44 / 1,190 (3.70%)         44         44 / 1,190 (3.70%)
    ulmus                                 1 / 604 (0.17%)          1            1 / 604 (0.17%)
    yucca                               7 / 1,296 (0.54%)          7          7 / 1,296 (0.54%)</pre></details></td></tr>
    <tr><td rowspan="3">GLanCE land cover</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.612</td><td align="right">0.564 ⚠️</td><td align="right">–</td><td align="right"><b>0.643</b></td><td align="right">0.641</td></tr>
    <tr><td>Linear probe</td><td align="right">0.630</td><td align="right">0.613 ⚠️</td><td align="right">–</td><td align="right"><b>0.671</b></td><td align="right">0.657</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.641</td><td align="right">0.591 ⚠️</td><td align="right">–</td><td align="right"><b>0.654</b></td><td align="right">0.646</td></tr>
    <tr><td colspan="8">⚠️ <b>TESSERA v1.0</b>: no embedding for 62% of the samples, so scored on the rest only.<br><details><summary>Missing embeddings: AlphaEarth, TESSERA v1.0, OlmoEarth v1.3, OlmoEarth v1.3 (64-d)</summary><pre>MISSING EMBEDDINGS: alphaearth has no valid embedding for 221 / 34,885 (0.63%) pixels of this benchmark, affecting 221 / 34,885 (0.63%) samples (221 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                221 / 34,885 (0.63%)        221       221 / 34,885 (0.63%)
  train                                22 / 3,300 (0.67%)         22         22 / 3,300 (0.67%)
    water                                 2 / 300 (0.67%)          2            2 / 300 (0.67%)
    developed                             4 / 300 (1.33%)          4            4 / 300 (1.33%)
    soil                                  1 / 300 (0.33%)          1            1 / 300 (0.33%)
    rock                                  2 / 300 (0.67%)          2            2 / 300 (0.67%)
    sand                                  4 / 300 (1.33%)          4            4 / 300 (1.33%)
    evergreen                             1 / 300 (0.33%)          1            1 / 300 (0.33%)
    shrub                                 2 / 300 (0.67%)          2            2 / 300 (0.67%)
    grassland                             4 / 300 (1.33%)          4            4 / 300 (1.33%)
    agriculture                           2 / 300 (0.67%)          2            2 / 300 (0.67%)
  test                               199 / 31,585 (0.63%)        199       199 / 31,585 (0.63%)
    water                               6 / 1,167 (0.51%)          6          6 / 1,167 (0.51%)
    developed                            16 / 878 (1.82%)         16           16 / 878 (1.82%)
    soil                                  1 / 291 (0.34%)          1            1 / 291 (0.34%)
    rock                                 17 / 921 (1.85%)         17           17 / 921 (1.85%)
    sand                                6 / 1,195 (0.50%)          6          6 / 1,195 (0.50%)
    deciduous                           7 / 2,700 (0.26%)          7          7 / 2,700 (0.26%)
    evergreen                          11 / 5,959 (0.18%)         11         11 / 5,959 (0.18%)
    mixed                               4 / 2,425 (0.16%)          4          4 / 2,425 (0.16%)
    shrub                              23 / 2,118 (1.09%)         23         23 / 2,118 (1.09%)
    grassland                          64 / 6,952 (0.92%)         64         64 / 6,952 (0.92%)
    agriculture                        44 / 6,979 (0.63%)         44         44 / 6,979 (0.63%)
—
MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 21,754 / 34,885 (62.36%) pixels of this benchmark, affecting 21,754 / 34,885 (62.36%) samples (21,754 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                            21,754 / 34,885 (62.36%)     21,754   21,754 / 34,885 (62.36%)
  train                            2,104 / 3,300 (63.76%)      2,104     2,104 / 3,300 (63.76%)
    water                              207 / 300 (69.00%)        207         207 / 300 (69.00%)
    developed                          145 / 300 (48.33%)        145         145 / 300 (48.33%)
    soil                               210 / 300 (70.00%)        210         210 / 300 (70.00%)
    rock                               221 / 300 (73.67%)        221         221 / 300 (73.67%)
    sand                               240 / 300 (80.00%)        240         240 / 300 (80.00%)
    deciduous                          161 / 300 (53.67%)        161         161 / 300 (53.67%)
    evergreen                          213 / 300 (71.00%)        213         213 / 300 (71.00%)
    mixed                              183 / 300 (61.00%)        183         183 / 300 (61.00%)
    shrub                              165 / 300 (55.00%)        165         165 / 300 (55.00%)
    grassland                          206 / 300 (68.67%)        206         206 / 300 (68.67%)
    agriculture                        153 / 300 (51.00%)        153         153 / 300 (51.00%)
  test                           19,650 / 31,585 (62.21%)     19,650   19,650 / 31,585 (62.21%)
    water                            790 / 1,167 (67.69%)        790       790 / 1,167 (67.69%)
    developed                          441 / 878 (50.23%)        441         441 / 878 (50.23%)
    soil                               209 / 291 (71.82%)        209         209 / 291 (71.82%)
    rock                               698 / 921 (75.79%)        698         698 / 921 (75.79%)
    sand                             980 / 1,195 (82.01%)        980       980 / 1,195 (82.01%)
    deciduous                      1,481 / 2,700 (54.85%)      1,481     1,481 / 2,700 (54.85%)
    evergreen                      4,382 / 5,959 (73.54%)      4,382     4,382 / 5,959 (73.54%)
    mixed                          1,446 / 2,425 (59.63%)      1,446     1,446 / 2,425 (59.63%)
    shrub                          1,194 / 2,118 (56.37%)      1,194     1,194 / 2,118 (56.37%)
    grassland                      4,809 / 6,952 (69.17%)      4,809     4,809 / 6,952 (69.17%)
    agriculture                    3,220 / 6,979 (46.14%)      3,220     3,220 / 6,979 (46.14%)
—
MISSING EMBEDDINGS: olmoearth_v1_3 has no valid embedding for 5 / 34,885 (0.01%) pixels of this benchmark, affecting 5 / 34,885 (0.01%) samples (5 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                  5 / 34,885 (0.01%)          5         5 / 34,885 (0.01%)
  train                                 0 / 3,300 (0.00%)          0          0 / 3,300 (0.00%)
  test                                 5 / 31,585 (0.02%)          5         5 / 31,585 (0.02%)
    grassland                           5 / 6,952 (0.07%)          5          5 / 6,952 (0.07%)
—
MISSING EMBEDDINGS: olmoearth_v1_3_64d has no valid embedding for 5 / 34,885 (0.01%) pixels of this benchmark, affecting 5 / 34,885 (0.01%) samples (5 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                  5 / 34,885 (0.01%)          5         5 / 34,885 (0.01%)
  train                                 0 / 3,300 (0.00%)          0          0 / 3,300 (0.00%)
  test                                 5 / 31,585 (0.02%)          5         5 / 31,585 (0.02%)
    grassland                           5 / 6,952 (0.07%)          5          5 / 6,952 (0.07%)</pre></details></td></tr>
    <tr><td rowspan="3">Canada crops, fine</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.561</td><td align="right">0.497 ⚠️</td><td align="right">–</td><td align="right"><b>0.582</b></td><td align="right">0.568</td></tr>
    <tr><td>Linear probe</td><td align="right">0.495</td><td align="right">0.472 ⚠️</td><td align="right">–</td><td align="right"><b>0.565</b></td><td align="right">0.510</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.559</td><td align="right">0.484 ⚠️</td><td align="right">–</td><td align="right">0.571</td><td align="right"><b>0.578</b></td></tr>
    <tr><td colspan="8">⚠️ <b>TESSERA v1.0</b>: no embedding for 70% of the samples, so scored on the rest only.<br><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 10,231 / 14,566 (70.24%) pixels of this benchmark, affecting 10,231 / 14,566 (70.24%) samples (10,231 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                            10,231 / 14,566 (70.24%)     10,231   10,231 / 14,566 (70.24%)
  train                            3,816 / 5,565 (68.57%)      3,816     3,816 / 5,565 (68.57%)
    Barley (Undiff)                     49 / 110 (44.55%)         49          49 / 110 (44.55%)
    Oats                                78 / 123 (63.41%)         78          78 / 123 (63.41%)
    Spring Wheat                         69 / 99 (69.70%)         69           69 / 99 (69.70%)
    Winter Wheat                       344 / 390 (88.21%)        344         344 / 390 (88.21%)
    Corn                               407 / 500 (81.40%)        407         407 / 500 (81.40%)
    Pasture/Forage                       74 / 93 (79.57%)         74           74 / 93 (79.57%)
    Alfalfa                            221 / 257 (85.99%)        221         221 / 257 (85.99%)
    Mixed Forage                       247 / 500 (49.40%)        247         247 / 500 (49.40%)
    Pasture                            299 / 500 (59.80%)        299         299 / 500 (59.80%)
    Unimproved Pasture                 171 / 250 (68.40%)        171         171 / 250 (68.40%)
    Blueberry (Undiff)                  35 / 112 (31.25%)         35          35 / 112 (31.25%)
    Canola/Rapeseed                      60 / 68 (88.24%)         60           60 / 68 (88.24%)
    Soybeans                           407 / 500 (81.40%)        407         407 / 500 (81.40%)
    Potatoes                            21 / 145 (14.48%)         21          21 / 145 (14.48%)
    Native Grassland                     45 / 68 (66.18%)         45           45 / 68 (66.18%)
    Shrubland                          146 / 249 (58.63%)        146         146 / 249 (58.63%)
    Urban                              196 / 291 (67.35%)        196         196 / 291 (67.35%)
    Barren                             110 / 141 (78.01%)        110         110 / 141 (78.01%)
    Water                               83 / 106 (78.30%)         83          83 / 106 (78.30%)
    Coniferous                         124 / 153 (81.05%)        124         124 / 153 (81.05%)
    Mixedwood                          326 / 361 (90.30%)        326         326 / 361 (90.30%)
    Wetland                            150 / 222 (67.57%)        150         150 / 222 (67.57%)
    Abandoned (Overgrown)               75 / 168 (44.64%)         75          75 / 168 (44.64%)
    Abandoned (Shrubs)                  79 / 159 (49.69%)         79          79 / 159 (49.69%)
  test                             6,415 / 9,001 (71.27%)      6,415     6,415 / 9,001 (71.27%)
    Barley (Undiff)                      41 / 74 (55.41%)         41           41 / 74 (55.41%)
    Oats                                 64 / 82 (78.05%)         64           64 / 82 (78.05%)
    Spring Wheat                         47 / 66 (71.21%)         47           47 / 66 (71.21%)
    Winter Wheat                       239 / 260 (91.92%)        239         239 / 260 (91.92%)
    Corn                           1,288 / 1,546 (83.31%)      1,288     1,288 / 1,546 (83.31%)
    Pasture/Forage                       50 / 63 (79.37%)         50           50 / 63 (79.37%)
    Alfalfa                            156 / 172 (90.70%)        156         156 / 172 (90.70%)
    Mixed Forage                   1,558 / 2,768 (56.29%)      1,558     1,558 / 2,768 (56.29%)
    Pasture                            478 / 628 (76.11%)        478         478 / 628 (76.11%)
    Unimproved Pasture                 115 / 167 (68.86%)        115         115 / 167 (68.86%)
    Blueberry (Undiff)                   15 / 75 (20.00%)         15           15 / 75 (20.00%)
    Canola/Rapeseed                      39 / 46 (84.78%)         39           39 / 46 (84.78%)
    Soybeans                       1,402 / 1,673 (83.80%)      1,402     1,402 / 1,673 (83.80%)
    Potatoes                             23 / 97 (23.71%)         23           23 / 97 (23.71%)
    Native Grassland                     34 / 46 (73.91%)         34           34 / 46 (73.91%)
    Shrubland                           96 / 167 (57.49%)         96          96 / 167 (57.49%)
    Urban                              129 / 194 (66.49%)        129         129 / 194 (66.49%)
    Barren                               77 / 94 (81.91%)         77           77 / 94 (81.91%)
    Water                                59 / 72 (81.94%)         59           59 / 72 (81.94%)
    Coniferous                          91 / 102 (89.22%)         91          91 / 102 (89.22%)
    Mixedwood                          214 / 242 (88.43%)        214         214 / 242 (88.43%)
    Wetland                             94 / 149 (63.09%)         94          94 / 149 (63.09%)
    Abandoned (Overgrown)               43 / 112 (38.39%)         43          43 / 112 (38.39%)
    Abandoned (Shrubs)                  63 / 106 (59.43%)         63          63 / 106 (59.43%)</pre></details></td></tr>
    <tr><td rowspan="3">LUCAS land use</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.201</td><td align="right">0.194</td><td align="right">–</td><td align="right"><b>0.276</b></td><td align="right">0.274</td></tr>
    <tr><td>Linear probe</td><td align="right">0.220</td><td align="right">0.222</td><td align="right">–</td><td align="right"><b>0.315</b></td><td align="right">0.295</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.207</td><td align="right">0.172</td><td align="right">–</td><td align="right">0.247</td><td align="right"><b>0.252</b></td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 474 / 226,858 (0.21%) pixels of this benchmark, affecting 474 / 226,858 (0.21%) samples (474 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                               474 / 226,858 (0.21%)        474      474 / 226,858 (0.21%)
  train                                16 / 4,500 (0.36%)         16         16 / 4,500 (0.36%)
    semi-natural_and_natural_areas_not_in_use            1 / 300 (0.33%)          1            1 / 300 (0.33%)
    forestry                              1 / 300 (0.33%)          1            1 / 300 (0.33%)
    road_transport                        1 / 300 (0.33%)          1            1 / 300 (0.33%)
    amenities_museums_leisure             4 / 300 (1.33%)          4            4 / 300 (1.33%)
    residential                           5 / 300 (1.67%)          5            5 / 300 (1.67%)
    community_services                    1 / 300 (0.33%)          1            1 / 300 (0.33%)
    electricity_gas_and_thermal_power_distribution            1 / 300 (0.33%)          1            1 / 300 (0.33%)
    commerce                              1 / 300 (0.33%)          1            1 / 300 (0.33%)
    mining_and_quarrying                  1 / 300 (0.33%)          1            1 / 300 (0.33%)
  test                              458 / 222,358 (0.21%)        458      458 / 222,358 (0.21%)
    agriculture_(excluding_fallow_land_and_kitchen_gardens)      107 / 121,309 (0.09%)        107      107 / 121,309 (0.09%)
    semi-natural_and_natural_areas_not_in_use       119 / 24,198 (0.49%)        119       119 / 24,198 (0.49%)
    forestry                         133 / 48,649 (0.27%)        133       133 / 48,649 (0.27%)
    road_transport                     16 / 7,037 (0.23%)         16         16 / 7,037 (0.23%)
    amenities_museums_leisure          15 / 1,273 (1.18%)         15         15 / 1,273 (1.18%)
    other_abandoned_areas               3 / 1,460 (0.21%)          3          3 / 1,460 (0.21%)
    residential                        42 / 9,937 (0.42%)         42         42 / 9,937 (0.42%)
    kitchen_garden                        2 / 824 (0.24%)          2            2 / 824 (0.24%)
    logistics_and_storage                 1 / 206 (0.49%)          1            1 / 206 (0.49%)
    fallow_land                         5 / 5,272 (0.09%)          5          5 / 5,272 (0.09%)
    community_services                    4 / 902 (0.44%)          4            4 / 902 (0.44%)
    sport                                 3 / 454 (0.66%)          3            3 / 454 (0.66%)
    electricity_gas_and_thermal_power_distribution            1 / 163 (0.61%)          1            1 / 163 (0.61%)
    commerce                              4 / 417 (0.96%)          4            4 / 417 (0.96%)
    mining_and_quarrying                  3 / 257 (1.17%)          3            3 / 257 (1.17%)</pre></details></td></tr>
    <tr><td rowspan="3">Canada crops, coarse</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.633</td><td align="right">0.527 ⚠️</td><td align="right">–</td><td align="right"><b>0.684</b></td><td align="right">0.672</td></tr>
    <tr><td>Linear probe</td><td align="right">0.588</td><td align="right">0.526 ⚠️</td><td align="right">–</td><td align="right"><b>0.674</b></td><td align="right">0.633</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.605</td><td align="right">0.526 ⚠️</td><td align="right">–</td><td align="right"><b>0.633</b></td><td align="right">0.632</td></tr>
    <tr><td colspan="8">⚠️ <b>TESSERA v1.0</b>: no embedding for 71% of the samples, so scored on the rest only.<br><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 11,418 / 16,079 (71.01%) pixels of this benchmark, affecting 11,418 / 16,079 (71.01%) samples (11,418 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                            11,418 / 16,079 (71.01%)     11,418   11,418 / 16,079 (71.01%)
  train                            1,857 / 2,831 (65.60%)      1,857     1,857 / 2,831 (65.60%)
    Agr. - Cereals                     372 / 500 (74.40%)        372         372 / 500 (74.40%)
    Agr. - Forages                     280 / 500 (56.00%)        280         280 / 500 (56.00%)
    Agr. - Fruits (Berry &amp; Annual)         114 / 207 (55.07%)        114         114 / 207 (55.07%)
    Agr. - Fruits (Trees)                50 / 75 (66.67%)         50           50 / 75 (66.67%)
    Agr. - Oilseeds                    415 / 500 (83.00%)        415         415 / 500 (83.00%)
    Agr. - Pulses                        64 / 76 (84.21%)         64           64 / 76 (84.21%)
    Agr. - Vegetables                  124 / 277 (44.77%)        124         124 / 277 (44.77%)
    Agr. - Others                      146 / 196 (74.49%)        146         146 / 196 (74.49%)
    Non-Agr.                           292 / 500 (58.40%)        292         292 / 500 (58.40%)
  test                            9,561 / 13,248 (72.17%)      9,561    9,561 / 13,248 (72.17%)
    Agr. - Cereals                 2,448 / 3,059 (80.03%)      2,448     2,448 / 3,059 (80.03%)
    Agr. - Forages                 3,162 / 4,914 (64.35%)      3,162     3,162 / 4,914 (64.35%)
    Agr. - Fruits (Berry &amp; Annual)          66 / 138 (47.83%)         66          66 / 138 (47.83%)
    Agr. - Fruits (Trees)                46 / 51 (90.20%)         46           46 / 51 (90.20%)
    Agr. - Oilseeds                1,527 / 1,797 (84.97%)      1,527     1,527 / 1,797 (84.97%)
    Agr. - Pulses                        48 / 51 (94.12%)         48           48 / 51 (94.12%)
    Agr. - Vegetables                   88 / 186 (47.31%)         88          88 / 186 (47.31%)
    Agr. - Others                       91 / 132 (68.94%)         91          91 / 132 (68.94%)
    Non-Agr.                       2,085 / 2,920 (71.40%)      2,085     2,085 / 2,920 (71.40%)</pre></details></td></tr>
    <tr><td rowspan="3">Oil palm</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.405</td><td align="right">0.320 ⚠️</td><td align="right">–</td><td align="right">0.436</td><td align="right"><b>0.438</b></td></tr>
    <tr><td>Linear probe</td><td align="right"><b>0.518</b></td><td align="right">0.254 ⚠️</td><td align="right">–</td><td align="right">0.485</td><td align="right">0.511</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.496</td><td align="right">0.395 ⚠️</td><td align="right">–</td><td align="right"><b>0.512</b></td><td align="right">0.500</td></tr>
    <tr><td colspan="8">⚠️ <b>TESSERA v1.0</b>: no embedding for 86% of the samples, so scored on the rest only.<br><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 15,011 / 17,477 (85.89%) pixels of this benchmark, affecting 15,011 / 17,477 (85.89%) samples (15,011 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                            15,011 / 17,477 (85.89%)     15,011   15,011 / 17,477 (85.89%)
  train                                529 / 600 (88.17%)        529         529 / 600 (88.17%)
    Other                              174 / 200 (87.00%)        174         174 / 200 (87.00%)
    Industrial oil palm                179 / 200 (89.50%)        179         179 / 200 (89.50%)
    Smallholder oil palm               176 / 200 (88.00%)        176         176 / 200 (88.00%)
  test                           14,482 / 16,877 (85.81%)     14,482   14,482 / 16,877 (85.81%)
    Other                        13,980 / 16,323 (85.65%)     13,980   13,980 / 16,323 (85.65%)
    Industrial oil palm                413 / 461 (89.59%)        413         413 / 461 (89.59%)
    Smallholder oil palm                 89 / 93 (95.70%)         89           89 / 93 (95.70%)</pre></details></td></tr>
    <tr><td rowspan="3">Ethiopia crops</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.289</td><td align="right">0.240 ⚠️</td><td align="right">–</td><td align="right">0.310</td><td align="right"><b>0.317</b></td></tr>
    <tr><td>Linear probe</td><td align="right">0.285</td><td align="right">0.244 ⚠️</td><td align="right">–</td><td align="right"><b>0.327</b></td><td align="right">0.269</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.296</td><td align="right">0.069 ⚠️</td><td align="right">–</td><td align="right">0.306</td><td align="right"><b>0.323</b></td></tr>
    <tr><td colspan="8">⚠️ <b>TESSERA v1.0</b>: no embedding for 92% of the samples, so scored on the rest only.<br><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 2,332 / 2,530 (92.17%) pixels of this benchmark, affecting 2,332 / 2,530 (92.17%) samples (2,332 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                              2,332 / 2,530 (92.17%)      2,332     2,332 / 2,530 (92.17%)
  train                                563 / 574 (98.08%)        563         563 / 574 (98.08%)
    wheat                              370 / 377 (98.14%)        370         370 / 377 (98.14%)
    barley                               79 / 82 (96.34%)         79           79 / 82 (96.34%)
    maize                                65 / 66 (98.48%)         65           65 / 66 (98.48%)
    teff                                49 / 49 (100.00%)         49          49 / 49 (100.00%)
  test                             1,769 / 1,956 (90.44%)      1,769     1,769 / 1,956 (90.44%)
    wheat                          1,525 / 1,700 (89.71%)      1,525     1,525 / 1,700 (89.71%)
    barley                               17 / 20 (85.00%)         17           17 / 20 (85.00%)
    maize                                26 / 30 (86.67%)         26           26 / 30 (86.67%)
    teff                               201 / 206 (97.57%)        201         201 / 206 (97.57%)</pre></details></td></tr>
    <tr><td rowspan="3">LCMAP land use</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.742</td><td align="right">0.700</td><td align="right">–</td><td align="right">0.767</td><td align="right"><b>0.768</b></td></tr>
    <tr><td>Linear probe</td><td align="right">0.762</td><td align="right">0.719</td><td align="right">–</td><td align="right"><b>0.792</b></td><td align="right">0.785</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.745</td><td align="right">0.707</td><td align="right">–</td><td align="right"><b>0.771</b></td><td align="right">0.768</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: AlphaEarth, TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: alphaearth has no valid embedding for 4 / 26,513 (0.02%) pixels of this benchmark, affecting 4 / 26,513 (0.02%) samples (4 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                  4 / 26,513 (0.02%)          4         4 / 26,513 (0.02%)
  train                                 0 / 1,800 (0.00%)          0          0 / 1,800 (0.00%)
  test                                 4 / 24,713 (0.02%)          4         4 / 24,713 (0.02%)
    Other                               4 / 1,533 (0.26%)          4          4 / 1,533 (0.26%)
—
MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 414 / 26,513 (1.56%) pixels of this benchmark, affecting 414 / 26,513 (1.56%) samples (414 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                414 / 26,513 (1.56%)        414       414 / 26,513 (1.56%)
  train                                72 / 1,800 (4.00%)         72         72 / 1,800 (4.00%)
    Developed                             3 / 300 (1.00%)          3            3 / 300 (1.00%)
    Forest                                2 / 300 (0.67%)          2            2 / 300 (0.67%)
    Other                               63 / 300 (21.00%)         63          63 / 300 (21.00%)
    Non-forest Wetland                    4 / 300 (1.33%)          4            4 / 300 (1.33%)
  test                               342 / 24,713 (1.38%)        342       342 / 24,713 (1.38%)
    Developed                           8 / 1,368 (0.58%)          8          8 / 1,368 (0.58%)
    Agriculture                         8 / 4,116 (0.19%)          8          8 / 4,116 (0.19%)
    Forest                             26 / 7,843 (0.33%)         26         26 / 7,843 (0.33%)
    Other                            287 / 1,533 (18.72%)        287       287 / 1,533 (18.72%)
    Rangeland                           6 / 9,510 (0.06%)          6          6 / 9,510 (0.06%)
    Non-forest Wetland                    7 / 343 (2.04%)          7            7 / 343 (2.04%)</pre></details></td></tr>
    <tr><td rowspan="3">TreeSatAI L3</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.577</td><td align="right">0.602</td><td align="right"><b>0.658</b></td><td align="right">0.602</td><td align="right">0.562</td></tr>
    <tr><td>Linear probe</td><td align="right">0.290</td><td align="right">0.431</td><td align="right"><b>0.434</b></td><td align="right">0.423</td><td align="right">0.331</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.614</td><td align="right">0.639</td><td align="right">0.679</td><td align="right"><b>0.684</b></td><td align="right">0.656</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 19 / 50,381 (0.04%) pixels of this benchmark, affecting 19 / 50,381 (0.04%) samples (19 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                 19 / 50,381 (0.04%)         19        19 / 50,381 (0.04%)
  train                               17 / 45,337 (0.04%)         17        17 / 45,337 (0.04%)
    alder                               1 / 2,316 (0.04%)          1          1 / 2,316 (0.04%)
    black pine                            9 / 377 (2.39%)          9            9 / 377 (2.39%)
    cleared                             1 / 3,701 (0.03%)          1          1 / 3,701 (0.03%)
    english oak                         1 / 3,100 (0.03%)          1          1 / 3,100 (0.03%)
    european ash                        3 / 2,379 (0.13%)          3          3 / 2,379 (0.13%)
    sycamore maple                      2 / 2,539 (0.08%)          2          2 / 2,539 (0.08%)
  test                                  2 / 5,044 (0.04%)          2          2 / 5,044 (0.04%)
    black pine                             2 / 44 (4.55%)          2             2 / 44 (4.55%)</pre></details></td></tr>
    <tr><td rowspan="3">LCMAP land cover</td><td rowspan="3">F1 (macro)</td><td>KNN (k=5)</td><td align="right">0.620</td><td align="right">0.598</td><td align="right">–</td><td align="right"><b>0.635</b></td><td align="right"><b>0.635</b></td></tr>
    <tr><td>Linear probe</td><td align="right">0.646</td><td align="right">0.624</td><td align="right">–</td><td align="right"><b>0.662</b></td><td align="right">0.651</td></tr>
    <tr><td>MLP (100)</td><td align="right">0.640</td><td align="right">0.628</td><td align="right">–</td><td align="right"><b>0.665</b></td><td align="right">0.658</td></tr>
    <tr><td colspan="8"><details><summary>Missing embeddings: AlphaEarth, TESSERA v1.0</summary><pre>MISSING EMBEDDINGS: alphaearth has no valid embedding for 4 / 26,510 (0.02%) pixels of this benchmark, affecting 4 / 26,510 (0.02%) samples (4 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                  4 / 26,510 (0.02%)          4         4 / 26,510 (0.02%)
  train                                 0 / 1,800 (0.00%)          0          0 / 1,800 (0.00%)
  test                                 4 / 24,710 (0.02%)          4         4 / 24,710 (0.02%)
    Water                               4 / 1,326 (0.30%)          4          4 / 1,326 (0.30%)
—
MISSING EMBEDDINGS: tessera_v1 has no valid embedding for 414 / 26,510 (1.56%) pixels of this benchmark, affecting 414 / 26,510 (1.56%) samples (414 of them without any pixel). These pixels are left out of training and scoring; check below whether the results are still representative.
  split / class                          samples affected  no pixels             pixels missing
  all                                414 / 26,510 (1.56%)        414       414 / 26,510 (1.56%)
  train                                78 / 1,800 (4.33%)         78         78 / 1,800 (4.33%)
    Impervious                            1 / 300 (0.33%)          1            1 / 300 (0.33%)
    Trees                                 3 / 300 (1.00%)          3            3 / 300 (1.00%)
    Water                               74 / 300 (24.67%)         74          74 / 300 (24.67%)
  test                               336 / 24,710 (1.36%)        336       336 / 24,710 (1.36%)
    Impervious                            2 / 192 (1.04%)          2            2 / 192 (1.04%)
    Grass/forb/herb                   30 / 13,545 (0.22%)         30        30 / 13,545 (0.22%)
    Trees                              27 / 6,815 (0.40%)         27         27 / 6,815 (0.40%)
    Water                            275 / 1,326 (20.74%)        275       275 / 1,326 (20.74%)
    Barren                                1 / 970 (0.10%)          1            1 / 970 (0.10%)
    Shrubs                              1 / 1,862 (0.05%)          1          1 / 1,862 (0.05%)</pre></details></td></tr>
  </tbody>
</table>

Run on 2026-12-08 to 2026-12-10 at tag `0.1.0`.

<!-- results:end -->

## For developers

### Setup

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Spheer-ai/arctica-bench.git
cd arctica-bench
uv sync
```

AlphaEarth, TESSERA and OlmoEarth embeddings are public. SpheerFM requires accepting the terms on [Hugging Face](https://huggingface.co/datasets/spheer/spheer-fm-embeddings) and authenticating with a [read token](https://huggingface.co/settings/tokens) via `hf auth login` or `HF_TOKEN`. Without access, leave it out of `scripts/update_results.py` runs with `--embeddings`, e.g. `--embeddings AlphaEarth "TESSERA v1.0"`.

### Run a benchmark

```python
from arctica_bench import run
from arctica_bench.benchmarks import TreeSatAIL2
from arctica_bench.embeddings import TesseraEmbeddingDataset
from arctica_bench.heads import LinearProbeHead

benchmark = TreeSatAIL2("data/", download=True)
scores = run(TesseraEmbeddingDataset(), benchmark, LinearProbeHead(), cache_root="cache/")
```

`run()` reads embeddings at benchmark locations only, streaming them anonymously from public cloud storage (no AWS credentials needed). `cache_root` caches extracted embeddings for subsequent runs. Pass `smoke_test_fraction=0.02` for a quick first try on 2% of the samples.

PASTIS is cross-validated over five folds as in its paper: `run_folds()` runs each fold with a new head and scores the pooled test predictions. The folds share one draw of points and one cache entry:

```python
from arctica_bench import run_folds
from arctica_bench.benchmarks import PASTIS

folds = PASTIS("data/pastis", download=True).folds()
scores = run_folds(TesseraEmbeddingDataset(), folds, LinearProbeHead, cache_root="cache/")
```

PLANTEUR's official split and five leave-one-island-out folds are separate benchmarks: `PLANTEUR("data/planteur", download=True)` and `PLANTEUR(..., held_out="guadeloupe")`, each run with `run()`.

### Generate results

```bash
uv run python scripts/update_results.py --data-root data/ --cache-root cache/
```

The script runs combinations absent from `results/results.json` and regenerates the Results section. Use `--rerun` to recompute stored results and `--slow` to include nine AlphaEarth evaluations with costly, spatially scattered reads, PASTIS and PLANTEUR. Use `--smoke-test-fraction 0.02` (optionally with `--embeddings NAME ...`) for a quick run on 2% of each split's samples: its scores are marked as smoke tests in the Results section until a full run replaces them. Register additional benchmarks, embedding datasets, or heads at the top of `scripts/update_results.py`.

To redraw the chart above the results table from `results/results.json`:

```bash
uv run python scripts/plot_results.py
```

### Architecture

Each run combines three components:

```text
Benchmark          sample locations, years, labels, and splits
    ↓
EmbeddingDataset   published embeddings at those locations
    ↓
TrainingHead       fit on train split, score on test split
```

- **`Benchmark`** defines labels, sample locations, fixed splits, and metrics. `PointBenchmark` provides point labels; `PolygonBenchmark` (one label per polygon) and `RasterBenchmark` (a label map per tile) are placeholders, not yet implemented.
- **`EmbeddingDataset`** reads published embeddings. `subset()` returns a `DataArray` of pixels × embedding dimensions, loading only intersecting chunks or tiles. `GeoZarrEmbeddingDataset` supports GeoZarr, and `UTMZoneEmbeddingDataset` supports stores with a GeoZarr group per UTM zone (TESSERA, OlmoEarth); `StacCOGEmbeddingDataset` supports STAC catalogs of Cloud-Optimized GeoTIFFs. New formats can use the helpers in `arctica_bench/embeddings/subset.py`.
- **`TrainingHead`** fits on training pixels and scores test pixels: `KNNHead`, `LinearProbeHead`, or `MLPHead`.

### Planned extensions

- Support patch-based frozen models such as Clay, with UPerNet or CNN heads for raster tasks.
- Add regression heads and metrics for the AlphaEarth `aster_ged` evaluation.
- Add change detection for AlphaEarth `lcmap_lcc` and `lcmap_luc`, using embeddings from two years per sample.

### Contributing

Contributions and issue reports are welcome. Before submitting a pull request, run the tests and pre-commit checks (ruff and pyright):

```bash
uv run pytest
uvx pre-commit run --all-files
```

The tests run offline by default. Set `ARCTICA_NETWORK_TESTS=1` to also run the live tests against the published embeddings and benchmark data; the SpheerFM ones also need a Hugging Face token with access to the dataset, and are skipped without it.

To add a benchmark, embedding dataset or head, subclass `PointBenchmark`, `EmbeddingDataset` or `TrainingHead`; `MockBenchmark`, `MockEmbeddingDataset` and `MockHead` are minimal examples. Names must be unique, since the embedding cache is keyed on them.

## License

Arctica Bench is licensed under the [MIT License](LICENSE). It downloads benchmark data and reads embeddings at run time, and ships neither; they keep their own licences:

| Data | Licence |
| --- | --- |
| TreeSatAI | CC-BY-4.0 |
| AEF evaluations | CC-BY-4.0, except `us_trees` (CC-BY-NC-4.0) and `canada_crops_*` (Open Government Licence – Canada) |
| PASTIS | CC-BY-4.0 |
| PLANTEUR | ODC-BY |
| AlphaEarth embeddings (source.coop mosaic) | CC-BY-4.0 |
| TESSERA embeddings | CC0 |
| SpheerFM embeddings | CC-BY-NC-SA-4.0 |
| OlmoEarth embeddings | OlmoEarth Artifact License |

Check each source's terms before using its data, in particular for commercial use.

## Citation

If you use Arctica Bench, cite it with [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button), and cite the benchmark datasets and embedding models you use, linked in the tables above.
