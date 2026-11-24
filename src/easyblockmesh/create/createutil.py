"""
Utility functions used for creating geometries.
"""
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.settings import config


def validate_type(
    obj: Any, # noqa: ANN401
    expected: type
):
  """
  Check for isinstance(obj, expected). If condition is not met, raise a TypeError.
  """
  if not isinstance(obj, expected):
    msg = f"Expected {expected.__qualname__} got {type(obj).__name__}"
    raise TypeError(msg)


def validate_length(lenght: ebt.Scalar) -> float:
  """
  Validate abs(length) to avoid collapsed/degenerate geometries.
  """
  if abs(lenght) <= config.merge_tol:
    raise ValueError("The length is within merge tolerance.")
  return float(lenght)


def validate_radiuses(
    radius_outer: ebt.Scalar,
    radius_inner: ebt.Scalar
) -> tuple[float, float]:
  """
  Validate radiuses to avoid collapsed/degenerate circular geometries.
  """
  ro = float(radius_outer)
  ri = float(radius_inner)
  radiuses_flipped = ri > ro
  radiuses_positive = ro > 0 and ri > 0

  if not radiuses_positive:
    raise ValueError("Radius lenghts must be positive")

  if radiuses_flipped:
    raise ValueError("Outer radius must be greater than inner radius")

  validate_length(ro - ri)

  return ro, ri


def get_alignment(
    n0: ArrayLike,
    c0: ArrayLike,
    c1: ArrayLike
) -> float:
  """
  Returns dot product of direction vectors N0 and N1. N1 is computed by
  C1 - C0 where C0, and C1 are the base and target centroids.
  """
  # Test yield order with centroid diff and normals
  C0 = f.array_3d(c0, config.dtype_float).reshape(3)
  C1 = f.array_3d(c1, config.dtype_float).reshape(3)
  N0 = f.array_3d(n0, config.dtype_float).reshape(3)
  N1 = C1 - C0
  if f.near_zero(f.norm(N1)):
    raise ValueError("Detected collapsed solid. Centroid difference of P(w) and P(w + dw) yields zero within vsmall.")
  # If N1 and N0 align
  dot = np.dot(N0, N1)
  return float(dot)


if __name__ == "__main__":
  pass
