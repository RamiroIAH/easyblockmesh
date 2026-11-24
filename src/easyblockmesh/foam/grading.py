"""
Contains implementations inspired on the original OpenFOAM's grading descriptors.
"""
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

import easyblockmesh.ebtyping.ebtypes as ebt
from easyblockmesh.core.addressing import SupportsWireInstruction, WireInstruction
from easyblockmesh.foam.foamobject import FoamGradingObject
from easyblockmesh.foam.formatters import foam_vector
from easyblockmesh.settings import config

#---------------------------------------------*
# Inspired by original OpenFoam implementation*
#---------------------------------------------*

class ExpansionRatio(FoamGradingObject):
  """
  A scalar expansion ratio.
  """
  def __init__(self, expansion_ratio: float=1.0):
    r = max(config.vsmall, float(expansion_ratio))
    self.ratio = r
    self.correct()

  # OpenFoam implementation
  # gradingDescriptor.C
  def correct(self) -> Self:
    if self.ratio < 0:
      self.ratio = 1.0 / (-self.ratio)
    return self

  def inverse(self) -> "ExpansionRatio":
    return ExpansionRatio(1 / self.ratio)

  def foam_repr(self) -> str:
    return str(self.ratio)

  def __float__(self) -> float:
    return float(self.ratio)

  def __int__(self) -> int:
    return int(self.ratio)


class GradingSegment(FoamGradingObject):
  """
  Segment within a multi grading axis.
  """

  def __init__(
      self,
      length_fraction: float = 1.0,
      cell_fraction: float = 1.0,
      expansion_ratio: ExpansionRatio = 1.0
  ):
    self.length_fraction = max(config.vsmall, abs(float(length_fraction)))
    self.cell_fraction = max(config.vsmall, abs(float(cell_fraction)))
    self.expansion_ratio = ExpansionRatio(expansion_ratio)
    self.correct()

  def inverse(self) -> "GradingSegment":
    lf = self.length_fraction
    cf = self.cell_fraction
    er = self.expansion_ratio

    return GradingSegment(
      1.0 - lf if lf < 1.0 else 1.0,
      1.0 - cf if cf < 1.0 else 1.0,
      er.inverse(),
    )

  def correct(self) -> Self:
    self.expansion_ratio.correct()
    return self

  def as_array(self) -> NDArray:
    """
    The segment as a numpy array.
    """
    return np.array([
      self.length_fraction,
      self.cell_fraction,
      self.expansion_ratio
      ]
      , config.dtype_float
    )

  def foam_repr(self) -> str:
    return foam_vector(self.as_array())

  def __getitem__(self, key): # noqa: ANN001, ANN204
    segment = self.as_array()
    return segment[key]

  def __len__(self) -> int:
    return len(self.as_array())


class GradingDescriptor(FoamGradingObject):
  """
  Container for grading expansion ratios or grading segments.
  """

  def __init__(
      self,
      simple_ratio: ExpansionRatio = 1.0,
      segments: list[GradingSegment] | None = None
  ):
    self.simple_ratio: ExpansionRatio = ExpansionRatio(simple_ratio)
    self.segments: list[GradingSegment] = segments if segments is not None else []
    self.correct()

  @classmethod
  def from_segments(cls, segments: Iterable[GradingSegment]) -> "GradingDescriptor":
    """
    Construct a descriptor from an iterable of grading segments or array-like objects with
    shape (3,).
    """
    segment_iter = (GradingSegment(
        triple[0],
        triple[1],
        triple[2]
      ) for triple in segments)
    return cls(segments=list(segment_iter))

  def inverse(self) -> "GradingDescriptor":
    if self.is_multi():
      # Return the inverse of all segments
      return GradingDescriptor(
        simple_ratio=self.simple_ratio.inverse(),
        segments=[segment.inverse() for segment in self.segments]
      )
    # If not multigrading, return class with reverse simple grading
    return GradingDescriptor(self.simple_ratio.inverse())

  def correct(self) -> Self:
    if self.is_multi():
      # Normalise by adding total of length and cell fractions
      lf, cf, _ = self.segment_array().sum(axis=0)
      for segment in self.segments:
        segment.cell_fraction /= cf
        segment.length_fraction /= lf
        segment.correct()
    self.simple_ratio.correct()
    return self

  def add_segment(
      self,
      length_fraction: float = 1.0,
      cell_fraction: float = 1.0,
      expansion_ratio: ExpansionRatio = 1.0
  ) -> Self:
    """
    Add a grading segment to the descriptor.
    """
    self.segments.append(GradingSegment(length_fraction, cell_fraction, expansion_ratio))
    return self

  def is_multi(self) -> bool:
    """
    Returns true if grading descriptor contains at least one grading segment.
    """
    return len(self.segments) > 0

  def segment_array(self) -> NDArray:
    """
    The descriptor's grading segments as a numpy array.
    """
    if self.is_multi():
      return np.vstack([segment.as_array() for segment in self.segments])
    return np.array([], config.dtype_float)

  def foam_repr(self) -> str:
    if self.is_multi():
      return foam_vector(self.segment_array())
    return self.simple_ratio.foam_repr()


SupportsDescriptorInput = GradingDescriptor | ExpansionRatio | int | float | ArrayLike | None

def cast_descriptor(  # noqa: PLR0911
    descriptor: SupportsDescriptorInput
) -> GradingDescriptor | None:
  """
  Attempt to convert input data into a `GradingDescriptor` object. Returns None if
  input cannot be converted.
  """
  if descriptor is None:
    return None

  if isinstance(descriptor, GradingDescriptor):
    return descriptor

  if isinstance(descriptor, ExpansionRatio):
    return GradingDescriptor(simple_ratio=descriptor)

  # Attempt to cast from an array-like
  dscrpt_arr = np.asarray(descriptor)
  scalar_dim = 0
  if dscrpt_arr.ndim == scalar_dim:
    return GradingDescriptor(simple_ratio=float(dscrpt_arr))

  # At this point assume it is a (N, 3) array or iterable
  try:
    return GradingDescriptor.from_segments(descriptor)
  except IndexError:
    pass

  try:
    return GradingDescriptor(segments=dscrpt_arr.reshape(-1, 3).tolist())
  except ValueError:
    return None



@dataclass(slots=True)
class GradingBundle(ebt.SupportsCopy, SupportsWireInstruction):
  """
  Contains split count, expansion and wire instruction data to address block grading.
  """
  split_count : int | None = None
  expansion   : GradingDescriptor | None = None
  instruction : WireInstruction = field(init=False, default_factory=WireInstruction)

  def __post_init__(self):
    self.split_count: int | None = max(1, self.split_count) if isinstance(self.split_count, int) else None
    self.expansion: GradingDescriptor | None = cast_descriptor(self.expansion)

  def has_grading(self) -> bool:
    """
    Returns true if the expansion is a valid grading descriptor.
    """
    return isinstance(self.expansion, GradingDescriptor)

  def has_splitting(self) -> bool:
    """
    Returns true if the split count is an integer greater or equal to one.
    """
    if not isinstance(self.split_count, int):
      return False
    return self.split_count >= 1

  def expand(self, expansion: GradingDescriptor = 1) -> Self:
    """
    Set the expansion data.
    """
    self.expansion = cast_descriptor(expansion)
    if expansion is None:
      msg = f"Cannot use grading data {expansion} as valid descriptor."
      raise ValueError(msg)
    return self

  def split(self, split_count: int = 1) -> Self:
    """
    Set the split count (density) data.
    """
    self.split_count = max(1, int(split_count))
    return self

  def copy(self) -> Self:
    return deepcopy(self)


if __name__ == "__main__":
  pass
