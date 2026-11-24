"""
Library-defined types.
"""
from collections.abc import Callable
from functools import wraps
from typing import Concatenate, Self

from copy import deepcopy

import numpy as np
from numpy.typing import NDArray

# Mathematical
type Scalar = int | float

Parameter = float | NDArray
type ParametricSpace = Callable[Concatenate[Parameter, ...], NDArray]
type Parametrizer = Callable[Concatenate[NDArray, ...], ParametricSpace]

# Elements
type NDElements = NDArray[np.integer]
type NDIndices = NDArray[np.integer]
type LabeledElements = dict[str, NDElements]
type LabeledIndices = dict[str, NDIndices]
type ElementIndex = int
type CornerIndex = int
type Wire = tuple[int, int]
type WireAddress = tuple[ElementIndex, CornerIndex]

# OpenFOAM definitions
type VertexIndex = int
type AxisIndex = int
type EdgeIndex = int
type EdgeDefinition = tuple[VertexIndex, VertexIndex]
type FaceDefinition = tuple[VertexIndex, VertexIndex, VertexIndex, VertexIndex]

# Operation
type Operation[Tin, Tout] = Callable[[Tin], Tout]


def to_operation[Tin, Tout, **P](
    func: Callable[Concatenate[Tin, P], Tout]
) -> Callable[P, Callable[[Tin], Tout]]:
  """
  Decorator that converts a function taking `(data, *args, **kwargs)`
  into a partial operation factory taking `(*args, **kwargs)(data)`.
  """
  @wraps(func)
  def stored_operation(*op_args: P.args, **op_kw: P.kwargs) -> Operation[Tin, Tout]:
    def runner(data: Tin) -> Tout:
      return func(data, *op_args, **op_kw)
    return runner
  return stored_operation


class SupportsCopy:
  """
  Implements the `copy()` method. Used as an interface or mixin class.
  """
  def copy(self) -> Self:
    return deepcopy(self)


class SupportsLabeling:
  """
  Objects containing labels. Used as an interface or mixin class.
  """
  def __init__(self, label: str | None = None):
    self.set_label(label)

  def set_label(self, label: str | None = None) -> Self:
    """
    Set the object's label and return self.
    """
    self.label = str(label) if label is not None else None
    return self


if __name__ == "__main__":
  pass
