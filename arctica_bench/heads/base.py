from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Self

import numpy as np
import xarray as xr
from jaxtyping import Float, Shaped

from arctica_bench.schemas import LabelledPixels, Metric, Pixels, Predictions

# The plain arrays underneath, as `_fit` and `_predict` see them.
Features = Float[np.ndarray, "pixel band"]
Labels = Shaped[np.ndarray, " pixel"]


class TrainingHead(ABC):
    """A model trained on frozen embeddings (e.g. KNN, MLP).

    Heads take embeddings with dims `("pixel", "band")`, as `EmbeddingDataset.subset` produces
    them, with the true labels as a `label` coord on `pixel` (`run()` adds it). Features and
    labels travel together, so they cannot get out of step. Subclasses implement `_fit` and
    `_predict` on the plain arrays underneath.
    """

    name: str

    def fit(self, train: LabelledPixels) -> Self:
        """Train on the train split, a pixel array with a `label` coord."""
        self._fit(_features(train), train["label"].values)
        return self

    def predict(self, x: Pixels) -> Predictions:
        """Predict one label per pixel of `x`, keeping its `pixel` coords (`sample`, ...)."""
        coords = {k: v for k, v in x.coords.items() if "band" not in v.dims}
        return xr.DataArray(self._predict(_features(x)), dims="pixel", coords=coords, name="pred")

    def evaluate(self, test: LabelledPixels, metrics: Mapping[str, Metric]) -> dict[str, float]:
        """Score the predictions on the test split, a pixel array with a `label` coord."""
        y_true, y_pred = test["label"].values, self.predict(test).values
        return {name: float(metric(y_true, y_pred)) for name, metric in metrics.items()}

    @abstractmethod
    def _fit(self, x: Features, y: Labels) -> None:
        """Train on features `x` and their labels `y`."""

    @abstractmethod
    def _predict(self, x: Features) -> Labels:
        """Predict one label per row of `x`."""


def _features(x: Pixels) -> Features:
    return x.transpose("pixel", "band").values
