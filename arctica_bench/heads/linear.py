import numpy as np
from sklearn.linear_model import RidgeClassifier

from arctica_bench.heads.base import Features, Labels, TrainingHead


class LinearProbeHead(TrainingHead):
    """Least-squares linear classifier on the raw embeddings, as in AlphaEarth (Brown et al. 2025).

    One-vs-rest: each class gets a linear model with intercept, fitted by least squares to
    targets of +1 (that class) and -1 (the rest); a pixel gets the class with the highest
    score. `alpha` is the ridge penalty. The default 0 is the AlphaEarth paper's unregularised
    probe (supplement S4.1), which the OlmoEarth embedding evaluations also use.

    Embeddings are not standardised: without a penalty, rescaling the features doesn't change
    the predictions. The SVD solver gives the minimum-norm solution when there are fewer
    samples than bands, where the least-squares fit has no unique solution.
    """

    name = "linear_probe"

    def __init__(self, alpha: float = 0.0) -> None:
        self.alpha = alpha

    def _fit(self, x: Features, y: Labels) -> None:
        self.model_ = RidgeClassifier(alpha=self.alpha, solver="svd").fit(x, y)

    def _predict(self, x: Features) -> Labels:
        # The stubs allow a sparse result (for sparse targets); it is dense for dense `x`.
        return np.asarray(self.model_.predict(x))
