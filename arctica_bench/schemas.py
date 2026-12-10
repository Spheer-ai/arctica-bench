"""Type aliases for the data passed between benchmarks, embedding datasets and heads.

numpy arrays are annotated with jaxtyping, which names their dtype and dims, e.g.
`Float[np.ndarray, "pixel band"]`. jaxtyping does not cover xarray or geopandas, so their
aliases are `Annotated` types with a beartype validator: pyright sees a plain `xr.DataArray`
or `gpd.GeoDataFrame`, while the test suite checks dims, coords and columns at runtime with
beartype (see `tests/conftest.py`). Outside the tests nothing is checked.
"""

from collections.abc import Callable
from typing import Annotated

import geopandas as gpd
import numpy as np
import xarray as xr
from beartype.vale import Is
from jaxtyping import Shaped

# A metric scores true against predicted labels, e.g. `sklearn.metrics.accuracy_score`.
Metric = Callable[[Shaped[np.ndarray, " pixel"], Shaped[np.ndarray, " pixel"]], float]

# Embeddings in long format, dims `("pixel", "band")` in any order, with a `sample` coord on
# `pixel` (the row of the location each pixel belongs to), as `EmbeddingDataset.subset` returns.
Pixels = Annotated[
    xr.DataArray,
    Is[lambda a: set(a.dims) == {"pixel", "band"} and "sample" in a.coords],
]

# `Pixels` with the true label of each pixel as a `label` coord on `pixel`, as heads take them.
LabelledPixels = Annotated[
    xr.DataArray,
    Is[lambda a: set(a.dims) == {"pixel", "band"} and {"sample", "label"} <= set(a.coords)],
]

# One predicted label per pixel, dims `("pixel",)`.
Predictions = Annotated[xr.DataArray, Is[lambda a: a.dims == ("pixel",)]]

# Benchmark labels, with a leading `sample` dim aligned with the rows of `Benchmark.samples()`.
SampleLabels = Annotated[xr.DataArray, Is[lambda a: a.dims[:1] == ("sample",)]]

# Locations to read embeddings for: a `geometry` and a `year` column, and a CRS. Not validated
# here: `EmbeddingDataset.subset` raises a descriptive `ValueError` instead.
Locations = gpd.GeoDataFrame

# Benchmark samples: `Locations` with a `split` column, as `Benchmark.samples()` returns.
Samples = Annotated[
    gpd.GeoDataFrame,
    Is[lambda df: df.crs is not None and {"geometry", "year", "split"} <= set(df.columns)],
]
