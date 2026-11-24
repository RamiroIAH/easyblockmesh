from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import reduce
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.util.mathfuncs as f


def matrix_transform(
    points: ArrayLike,
    matrix: ArrayLike,
    origin: ArrayLike | None = None
) -> NDArray:
  """
  Transform points using an 3x3 transformation matrix around a specified origin.
  """
  pts = f.array_3d(points)
  M = np.asarray(matrix, pts.dtype)
  if origin is None:
    return pts @ M.T
  c0 = f.array_3d(origin, pts.dtype).reshape(3)
  return ((pts - c0) @ M.T) + c0


def translate(
    points: ArrayLike,
    vector: ArrayLike
) -> NDArray:
  """
  Translate points by vector.
  """
  pts = f.array_3d(points)
  v = f.array_3d(vector, pts.dtype)
  return pts + v


def scale(
  points: ArrayLike,
  sx: ebt.Scalar = 1.0,
  sy: ebt.Scalar = 1.0,
  sz: ebt.Scalar = 1.0,
  origin: ArrayLike | None = None
) -> NDArray:
  """
  Scale points using x, y, and z scaling factors.
  """
  pts = f.array_3d(points)
  sxf, syf, szf = f.scale_precheck(sx, sy, sz)
  S = np.asarray([sxf, syf, szf], pts.dtype)
  if origin is None:
    return S * pts
  c0 = f.array_3d(origin, pts.dtype).reshape(3)
  return (S * (pts - c0)) + c0


def iso_scale(
    points: ArrayLike,
    factor: ebt.Scalar=1.0,
    origin: ArrayLike | None = None
) -> NDArray:
  """
  Isotropic scale (sx = sy = sz).
  """
  return scale(points, factor, factor, factor, origin)


def rotate(
    points: ArrayLike,
    angle_deg: ebt.Scalar,
    axis: ArrayLike,
    origin: ArrayLike | None = None
) -> NDArray:
  """
  Rotation around an axis and pivot origin.
  """
  M = f.rotation_matrix(np.deg2rad(angle_deg), axis)
  return matrix_transform(points, M, origin)


def reflect(
    points: ArrayLike,
    plane_normal: ArrayLike,
    point_on_plane: ArrayLike,
) -> NDArray:
  """
  Reflection over a plane deifned by an origin and normal.
  """
  pts = f.array_3d(points)
  c0 = f.array_3d(point_on_plane, pts.dtype).reshape(3)
  n0 = f.unit(f.array_3d(plane_normal, pts.dtype).reshape(3))
  D = (pts - c0) @ n0
  return pts - 2.0 * D[..., np.newaxis] * n0


def shear(
    points: ArrayLike,
    shear_direction: ArrayLike,
    shear_normal: ArrayLike,
    factor: ebt.Scalar = 0.0,
    origin: ArrayLike | None = None
) -> NDArray:
  """
  Shear along a direction and normal vectors by a factor.
  """
  M = f.shear_matrix(shear_direction, shear_normal, factor)
  return matrix_transform(points, M, origin)


def plane_align(
    points: ArrayLike,
    current_normal: ArrayLike,
    target_normal: ArrayLike,
    origin: ArrayLike | None = None
) -> NDArray:
  """
  Rotation defined by the minimum rotation needed to align current vector to target vector.
  """
  M = f.align_rotation_matrix(current_normal, target_normal)
  return matrix_transform(points, M, origin)


#------------------------------*
# Operations
#------------------------------*

TranslateOp = ebt.to_operation(translate)
ScaleOp = ebt.to_operation(scale)
IsoScaleOp = ebt.to_operation(iso_scale)
RotateOp = ebt.to_operation(rotate)
ReflectOp = ebt.to_operation(reflect)
ShearOp = ebt.to_operation(shear)
PlaneAlignOp = ebt.to_operation(plane_align)

#------------------------------*
# Transformator classes
#------------------------------*

class SupportsTransforms(ABC):
  """
  Supports transformations through the transform() method. Used as an interface or mixin class.
  """

  @abstractmethod
  def transform(self):
    """
    Apply the transformation pipeline to the target point array.
    """
    ...


def reduce_transforms(pts: NDArray, operation: ebt.Operation) -> NDArray:
  return operation(pts)


@dataclass(slots=True)
class TransformTracker(SupportsTransforms, ebt.SupportsCopy):
  """
  Stores transform operations and applies a reduction through sync() or transform()
  """
  operations: list[ebt.Operation[NDArray, NDArray]] = field(default_factory=list)

  def add_operation(self, operation: ebt.Operation):
    """
    Add a transform operation to the operations list.
    """
    self.operations.append(operation)

  def transform(self, points: NDArray) -> NDArray:
    if len(self.operations) == 0:
      return points
    return reduce(reduce_transforms, self.operations, points)

  def __repr__(self) -> str:
    return f"{self.__class__.__qualname__}(num_operations={len(self.operations)})"


class LinearTransforms(SupportsTransforms, ebt.SupportsCopy):
  """
  Chain linear 3D transformations into a final operation
  """
  def __init__(self):
    self.tracker = TransformTracker()

  def transform(self, points: ArrayLike) -> NDArray:
    """
    Transform the target points using the current tracker's operation pipeline.
    """
    return self.tracker.transform(points)

  def translate(self, vector: ArrayLike) -> Self:
    """
    Add a translate operation to the tracker.
    """
    self.tracker.add_operation(TranslateOp(vector))
    return self

  def scale(
      self,
      sx: ebt.Scalar = 1.0,
      sy: ebt.Scalar = 1.0,
      sz: ebt.Scalar = 1.0,
      origin: ArrayLike | None = None,
  ) -> Self:
    """
    Add a scale operation to the tracker.
    """
    self.tracker.add_operation(ScaleOp(sx, sy, sz, origin))
    return self

  def iso_scale(
      self,
      factor: ebt.Scalar = 1.0,
      origin: ArrayLike | None = None
  ) -> Self:
    """
    Add a isotropic scale operation to the tracker.
    """
    return self.scale(factor, factor, factor, origin)

  def rotate(
      self,
      angle_deg: ebt.Scalar,
      axis: ArrayLike,
      origin: ArrayLike | None = None
  ) -> Self:
    """
    Add a rotation operation to the tracker.
    """
    self.tracker.add_operation(RotateOp(angle_deg, axis, origin))
    return self

  def plane_align(
      self,
      current_normal: ArrayLike,
      target_normal: ArrayLike,
      origin: ArrayLike | None = None
  ) -> Self:
    """
    Add a plane align operation to the tracker.
    """
    self.tracker.add_operation(PlaneAlignOp(current_normal, target_normal, origin))
    return self

  def __repr__(self) -> str:
    return f"{self.__class__.__qualname__}(num_transformations={len(self.tracker.operations)})"


if __name__ == "__main__":
  pass
