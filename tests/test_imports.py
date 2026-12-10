import importlib

import pytest


@pytest.mark.parametrize(
    "module", ["arctica_bench", "dask", "geopandas", "numpy", "sklearn", "xarray"]
)
def test_import(module: str):
    importlib.import_module(module)
