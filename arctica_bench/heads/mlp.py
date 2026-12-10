from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from arctica_bench.heads.base import Features, Labels, TrainingHead


class MLPHead(TrainingHead):
    """Multi-layer perceptron on standardised embeddings, one hidden layer of 100 by default.

    Training is stochastic (weight init, minibatch order), so `seed` fixes it.
    """

    name = "mlp"

    def __init__(
        self,
        hidden_layers: tuple[int, ...] = (100,),
        alpha: float = 1e-4,
        max_iter: int = 200,
        seed: int = 42,
    ) -> None:
        self.hidden_layers = hidden_layers
        self.alpha = alpha
        self.max_iter = max_iter
        self.seed = seed

    def _fit(self, x: Features, y: Labels) -> None:
        self.model_ = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=self.hidden_layers,
                alpha=self.alpha,
                max_iter=self.max_iter,
                random_state=self.seed,
            ),
        ).fit(x, y)

    def _predict(self, x: Features) -> Labels:
        return self.model_.predict(x)
