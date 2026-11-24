"""
Base module for OpenFOAM-related objects.
"""
from abc import ABC, abstractmethod
from typing import Self

import easyblockmesh.ebtyping.ebtypes as ebt


class FoamObject(ABC):
  """
  Implements the `foam_repr()` method.
  """

  @abstractmethod
  def foam_repr(self) -> str:
    """
    OpenFOAM representation of this FoamObject.
    """

  def __repr__(self) -> str:
    return self.foam_repr()


class FoamGradingObject(FoamObject, ebt.SupportsCopy):
  """
  Handle grading data as scalars, arrays or multi-grading objects.
  Implements the `inverse()` and `correct()` methods.
  """

  @abstractmethod
  def inverse(self) -> "FoamGradingObject":
    """
    Get the inverse of the grading object. For a scalar expansion ratio `r`, its inverse is `1/r`.
    """

  @abstractmethod
  def correct(self) -> "Self":
    """
    Correct the grading object in-place. A scalar ratio is corrected using the following logic:
    ```
    if ratio < 0:
      ratio = 1 / (-ratio)
    ```
    """


if __name__ == "__main__":
  pass


