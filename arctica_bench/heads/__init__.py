from arctica_bench.heads.base import TrainingHead
from arctica_bench.heads.knn import KNNHead
from arctica_bench.heads.linear import LinearProbeHead
from arctica_bench.heads.mlp import MLPHead
from arctica_bench.heads.mock import MockHead

__all__ = ["KNNHead", "LinearProbeHead", "MLPHead", "MockHead", "TrainingHead"]
