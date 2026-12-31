"""Joint inference of galaxy kinematics from orthogonal grism observations."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("DINGO")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
