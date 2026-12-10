from sklearn.neighbors import KNeighborsClassifier

from arctica_bench.heads.base import Features, Labels, TrainingHead


class KNNHead(TrainingHead):
    """k-nearest-neighbour classifier on the raw embeddings (Minkowski p=2, i.e. Euclidean)."""

    name = "knn"

    def __init__(self, k: int = 5) -> None:
        self.k = k

    def _fit(self, x: Features, y: Labels) -> None:
        self.model_ = KNeighborsClassifier(n_neighbors=self.k, n_jobs=-1).fit(x, y)

    def _predict(self, x: Features) -> Labels:
        return self.model_.predict(x)
