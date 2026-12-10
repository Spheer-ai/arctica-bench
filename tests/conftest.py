from beartype.claw import beartype_package

# Check the type hints of `arctica_bench` at runtime while testing: every annotated call,
# including the dtype and number of dims of numpy arrays and the dims, coords and columns of
# DataArrays and GeoDataFrames (see `arctica_bench.schemas`). Installed before any test module
# imports the package.
beartype_package("arctica_bench")
