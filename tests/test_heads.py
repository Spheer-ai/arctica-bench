import warnings
from functools import partial

import numpy as np
import pytest
import xarray as xr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier

from arctica_bench.benchmarks import MockBenchmark
from arctica_bench.embeddings import MockEmbeddingDataset
from arctica_bench.heads import KNNHead, LinearProbeHead, MLPHead, MockHead, TrainingHead
from arctica_bench.run import run

HEADS = [KNNHead, LinearProbeHead, MLPHead]

# The MLP does not converge within 200 iterations on random labels or tiny toy sets; expected.
pytestmark = pytest.mark.filterwarnings(
    f"ignore::{ConvergenceWarning.__module__}.ConvergenceWarning"
)


def _pixels(x: np.ndarray, y: np.ndarray) -> xr.DataArray:
    """Wrap (P, D) features as a pixel array with labels `y`, one sample per pixel."""
    return xr.DataArray(
        x,
        dims=("pixel", "band"),
        coords={"sample": ("pixel", np.arange(len(y))), "label": ("pixel", y)},
    )


def _blobs(n: int, seed: int) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return _pixels(rng.standard_normal((n, 8)) + 5.0 * y[:, None], y)


def _random(n: int, rng: np.random.Generator) -> xr.DataArray:
    return _pixels(rng.standard_normal((n, 8)), rng.integers(0, 5, n))


@pytest.mark.parametrize("head_cls", HEADS)
def test_fit_predict(head_cls: type[TrainingHead]):
    train = _blobs(100, seed=42)
    head = head_cls()
    assert head.fit(train) is head
    pred = head.predict(train[:10])
    assert pred.dims == ("pixel",)
    assert pred.shape == (10,)
    assert set(pred.values) <= set(train["label"].values)


@pytest.mark.parametrize("head_cls", [*HEADS, MockHead])
def test_predict_keeps_pixel_coords(head_cls: type[TrainingHead]):
    train = _blobs(20, seed=42)
    test = train.assign_coords(sample=("pixel", np.arange(20) + 100))
    pred = head_cls().fit(train).predict(test)
    assert set(pred.coords) == {"sample", "label"}
    np.testing.assert_array_equal(pred["sample"], test["sample"])


@pytest.mark.parametrize("head_cls", HEADS)
def test_dim_order_does_not_matter(head_cls: type[TrainingHead]):
    data = _blobs(50, seed=42)
    xr.testing.assert_equal(
        head_cls().fit(data).predict(data), head_cls().fit(data.T).predict(data.T)
    )


@pytest.mark.parametrize("head_cls", HEADS)
def test_separable(head_cls: type[TrainingHead]):
    head = head_cls().fit(_blobs(200, seed=42))
    test = _blobs(100, seed=43)
    assert (head.predict(test) == test["label"]).mean() > 0.9
    assert head.evaluate(test, {"accuracy": accuracy_score})["accuracy"] > 0.9


def test_evaluate():
    train = _pixels(np.zeros((4, 2)), np.array([1, 1, 1, 0]))
    test = _pixels(np.zeros((4, 2)), np.array([1, 0, 1, 2]))
    metrics = {"accuracy": accuracy_score, "f1_macro": partial(f1_score, average="macro")}
    scores = MockHead().fit(train).evaluate(test, metrics)  # always predicts 1
    assert scores == {"accuracy": 0.5, "f1_macro": pytest.approx(2 / 9)}
    assert all(type(v) is float for v in scores.values())


@pytest.mark.parametrize("head_cls", HEADS)
def test_run(head_cls: type[TrainingHead]):
    metrics = run(MockEmbeddingDataset(), MockBenchmark(), head_cls())
    assert set(metrics) == {"accuracy", "f1_macro"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


@pytest.mark.parametrize("head_cls", [*HEADS, MockHead])
def test_reproducible(head_cls: type[TrainingHead]):
    # Random labels give many near-ties, so this checks tie-breaking is stable too.
    rng = np.random.default_rng(42)
    train, test = _random(200, rng), _random(100, rng)
    first = head_cls().fit(train).predict(test)
    xr.testing.assert_equal(first, head_cls().fit(train).predict(test))
    head = head_cls().fit(train)
    xr.testing.assert_equal(first, head.fit(train).predict(test))


def test_knn_k():
    assert KNNHead().k == 5
    data = _random(50, np.random.default_rng(42))
    np.testing.assert_array_equal(KNNHead(k=1).fit(data).predict(data), data["label"])


def test_mlp_hidden_layers():
    assert MLPHead().hidden_layers == (100,)
    mlp = MLPHead(hidden_layers=(32, 16)).fit(_blobs(100, seed=42)).model_[-1]
    assert isinstance(mlp, MLPClassifier)
    assert [w.shape[1] for w in mlp.coefs_] == [32, 16, 1]


def test_mlp_seed():
    train = _blobs(100, seed=42)

    def first_weights(seed: int) -> np.ndarray:
        mlp = MLPHead(seed=seed).fit(train).model_[-1]
        assert isinstance(mlp, MLPClassifier)
        return mlp.coefs_[0]

    np.testing.assert_array_equal(first_weights(42), first_weights(42))
    assert not np.array_equal(first_weights(42), first_weights(43))


def test_linear_probe_is_least_squares():
    # One-vs-rest least squares on +-1 targets, unregularised: the AlphaEarth paper's probe.
    assert LinearProbeHead().alpha == 0.0
    data = _random(200, np.random.default_rng(42))
    x, y = data.values, data["label"].values
    classes = np.unique(y)
    targets = np.where(y[:, None] == classes, 1.0, -1.0)
    scores = LinearRegression().fit(x, targets).predict(x)
    expected = classes[scores.argmax(axis=1)]
    np.testing.assert_array_equal(LinearProbeHead().fit(data).predict(data), expected)


def test_linear_probe_fewer_samples_than_bands():
    # Least squares has no unique solution here; the SVD solver picks the minimum-norm one.
    data = _random(5, np.random.default_rng(42))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pred = LinearProbeHead().fit(data).predict(data)
    np.testing.assert_array_equal(pred, data["label"])
