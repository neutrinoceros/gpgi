"""gpgi: Fast particle deposition at post-processing time."""

from importlib.util import find_spec

from ._data_types import Dataset, Geometry, Grid, ParticleSet
from ._load import load

__all__ = [
    "load",
    "Dataset",
    "Geometry",
    "Grid",
    "ParticleSet",
]


_spec = find_spec("gpgi._lib")
if _spec is None or _spec.origin is None:  # pragma: no cover
    _IS_PY_LIB = None
else:
    _IS_PY_LIB = _spec.origin.endswith(".py")
del _spec
