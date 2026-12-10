import numpy as np

from arctica_bench.heads.base import Features, Labels, TrainingHead


class MockHead(TrainingHead):
    """Always predicts the most frequent training label."""

    name = "mock"

    def _fit(self, x: Features, y: Labels) -> None:
        values, counts = np.unique(y, return_counts=True)
        self.majority_ = values[np.argmax(counts)]

    def _predict(self, x: Features) -> Labels:
        return np.full(len(x), self.majority_)
