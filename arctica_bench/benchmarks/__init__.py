from arctica_bench.benchmarks.aef_evals import (
    AEF_EVALS,
    AfricaCropMask,
    CanadaCropsCoarse,
    CanadaCropsFine,
    DescalsOilPalm,
    EthiopiaCrops,
    GLanCE,
    LCMAPLandCover,
    LCMAPLandUse,
    LUCASLandCover,
    LUCASLandUse,
    USTrees,
    download_aef_evals,
)
from arctica_bench.benchmarks.base import (
    Benchmark,
    PointBenchmark,
    PolygonBenchmark,
    RasterBenchmark,
    Split,
)
from arctica_bench.benchmarks.mock import MockBenchmark
from arctica_bench.benchmarks.pastis import PASTIS, download_pastis
from arctica_bench.benchmarks.planteur import PLANTEUR, download_planteur
from arctica_bench.benchmarks.treesatai import (
    TreeSatAIL1,
    TreeSatAIL2,
    TreeSatAIL3,
    download_treesatai,
)

__all__ = [
    "AEF_EVALS",
    "AfricaCropMask",
    "Benchmark",
    "CanadaCropsCoarse",
    "CanadaCropsFine",
    "DescalsOilPalm",
    "EthiopiaCrops",
    "GLanCE",
    "LCMAPLandCover",
    "LCMAPLandUse",
    "LUCASLandCover",
    "LUCASLandUse",
    "MockBenchmark",
    "PASTIS",
    "PLANTEUR",
    "PointBenchmark",
    "PolygonBenchmark",
    "RasterBenchmark",
    "Split",
    "TreeSatAIL1",
    "TreeSatAIL2",
    "TreeSatAIL3",
    "USTrees",
    "download_aef_evals",
    "download_pastis",
    "download_planteur",
    "download_treesatai",
]
