"""
Base class definitions for geometry objects.
"""
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

import easyblockmesh.core.lookup as lkp
import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.transform.transform_3d as t3d
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.settings import config


def match_point_size(
    ref_points: ArrayLike,
    points: ArrayLike,
    label: str | None = None
) -> NDArray:
  """
  Returns `points` as an (N,3) array. If there is a size mismatch between
  the reference and target points, raise a ValueError.
  """
  check_trigger = True
  ref_pts = f.array_3d(ref_points).reshape(-1, 3)
  user_pts = f.array_3d(points, ref_pts.dtype).reshape(-1, 3)
  size_ref = len(ref_pts)
  size_user = len(user_pts)
  if ref_pts.size == 0:
    check_trigger = False

  matching_size = size_user == size_ref
  if not matching_size and check_trigger:
    label = f" {label} " if label is not None else " "
    msg = f"Cannot set {size_user} points for object{label}requiring {size_ref} points"
    raise ValueError(msg)
  return user_pts


def label_points(
    points: ArrayLike,
    method: Literal["qtz", "kdtree"] = "qtz",
    tol: float | None = None,
    kdtree_args: lkp.KDTreeArgs | None = None,
    ball_point_args: lkp.BallPointArgs|None=None
) -> tuple[NDArray, NDArray]:
  """
  Return unique members from a point database array and integer array representing the
  indices of first-seen unique members using a lookup engine.
  """
  # Create a global mapping based on unique nodes
  pts = f.array_3d(points)
  method = method.lower()
  if method == "kdtree":
    bp_args = ball_point_args if isinstance(ball_point_args, dict) else lkp.BallPointArgs()
    bp_args.update(r=tol)
    global_lookup, _ = lkp.kdtree_lookup(pts, pts, tol, kdtree_args, bp_args)
  else:
    global_lookup = lkp.quantized_lookup(pts, pts, tol)

  unique_labels, unique_index = np.unique(global_lookup, return_index=True)
  first_seen_ids = np.sort(unique_index)
  remapped_lookup = np.searchsorted(unique_labels, global_lookup)
  unique_points = pts[first_seen_ids]
  return unique_points, remapped_lookup


class SupportsPoints:
  """
  Objects containing points. Used as an interface or mixin class.
  """
  points: NDArray


class GeometryMixin(SupportsPoints, ebt.SupportsLabeling, ebt.SupportsCopy):
  """
  Implements geometry transformations and geometry-specific methods. Used as a mixin class.
  """
  def __init__(self):
    self.transform_tracker = t3d.TransformTracker()
    super().__init__()

  def centroid(self) -> NDArray:
    """
    Centroid of the object. Overlapping coordinates are filtered out.
    """
    # Avoid contribution from overlapping points within MERGE_TOL
    qtz = lkp.quantized_lookup(self.points, self.points)
    _, indices = np.unique(qtz, return_index=True)
    unique_pts = self.points[indices]
    return f.centroid(unique_pts)

  def has_points(self) -> bool:
    """
    Returns true if the object has points.
    """
    if self.points is None:
      return False
    if not hasattr(self.points, "__len__"):
      return False
    empty_size = 0
    return self.points.size != empty_size

  def move_points(self, new_points: ArrayLike) -> Self:
    pts = match_point_size(self.points, new_points, f"{self.__class__.__qualname__}")
    self.points = pts
    return self

  def transform_points(self, op: ebt.Operation[NDArray, NDArray]) -> Self:
    """
    Transform the object's points using a transform operation.
    """
    if self.has_points():
      self.move_points(op(self.points))
    return self

  def translate(self, vector: ArrayLike) -> Self:
    """
    Translate the geometry by a vector.
    """
    op = t3d.TranslateOp(vector)
    self.transform_tracker.add_operation(op)
    return self.transform_points(op)

  def scale(
      self,
      sx: ebt.Scalar = 1.0,
      sy: ebt.Scalar = 1.0,
      sz: ebt.Scalar = 1.0,
      origin: ArrayLike | None = None,
  ) -> Self:
    """
    Scale the geometry using x, y, and z scaling factors.
    """
    if origin is None:
      origin = self.centroid()
    op = t3d.ScaleOp(sx, sy, sz, origin)
    self.transform_tracker.add_operation(op)
    return self.transform_points(op)

  def iso_scale(
      self,
      factor: ebt.Scalar=1.0,
      origin: ArrayLike | None = None
  ) -> Self:
    """
    Scale the geometry using a uniform scaling factor.
    """
    return self.scale(factor, factor, factor, origin)

  def rotate(self, angle_deg: ebt.Scalar, axis: ArrayLike, origin: ArrayLike=None) -> Self:
    """Rotate the geometry around an axis by the target angle in degrees."""
    if origin is None:
      origin = self.centroid()
    op = t3d.RotateOp(angle_deg, axis, origin)
    self.transform_tracker.add_operation(op)
    return self.transform_points(op)

  def plane_align(
      self,
      current_normal: ArrayLike,
      target_normal: ArrayLike,
      origin: ArrayLike | None = None
  ) -> Self:
    """
    Rotate the geometry by the minimum needed to align current vector to target vector.
    """
    if origin is None:
      origin = self.centroid()
    op = t3d.PlaneAlignOp(current_normal, target_normal, origin)
    self.transform_tracker.add_operation(op)
    return self.transform_points(op)

  def transform_sync(self, sync_to: Self) -> Self:
    """
    Synchronize the geometry to a target using the target's transformation tracker.
    """
    self.transform_points(sync_to.transform_tracker.transform)
    self.transform_tracker.operations.extend(sync_to.transform_tracker.operations)
    return self

  @property
  def num_points(self) -> int:
    if not self.has_points():
      return 0
    return len(self.points)

  @property
  def x(self) -> NDArray:
    return self.points[...,0]

  @property
  def y(self) -> NDArray:
    return self.points[...,1]

  @property
  def z(self) -> NDArray:
    return self.points[...,2]

  def __repr__(self) -> str:
    return f"{self.__class__.__qualname__}(num_points={self.num_points}, label={self.label})"


class PointContainer:
  """Contains points. Used as a mixin class."""
  def __init__(self, points: ArrayLike):
    self.points = f.array_3d(points)


class Geometry(PointContainer, GeometryMixin):
  """
  Contains points and implements geometry-specific methods.
  """
  def __init__(self, points: ArrayLike):
    super().__init__(points)
    GeometryMixin.__init__(self)


class CompositeMixin(GeometryMixin, ABC):
  """
  Geometry object that stores sub geometry objects. Used as a mixin class.
  """
  def transform_points(self, op: ebt.Operation[NDArray, NDArray]) -> Self:
    super().transform_points(op)
    for part in self.parts:
      part.transform_points(op)
    return self

  def has_part_points(self) -> bool:
    """
    Returns true if any one of the geometry's parts have points.
    """
    return len(self.part_points) > 0

  @property
  @abstractmethod
  def parts(self) -> Iterable[Geometry]: ...

  @property
  def part_points(self) -> NDArray:
    to_stack = []
    for part in self.parts:
      if part.has_points():
        to_stack.append(part.points)
    if len(to_stack) == 0:
      return np.array([], config.dtype_float)
    return np.vstack(to_stack)

  @part_points.setter
  def part_points(self, points: ArrayLike):
    pts = match_point_size(self.part_points, points)
    shift = 0
    for part in self.parts:
      if part.has_points():
        part.move_points(pts[shift : shift + part.num_points])
        shift += part.num_points


class Composite(PointContainer, CompositeMixin):
  """
  Contains points and stores sub geometry objects.
  """
  def __init__(self, points: ArrayLike):
    super().__init__(points)
    CompositeMixin.__init__(self)


class SupportsGeometryGeneration(ABC, ebt.SupportsCopy):
  """
  Generates geometry through `create()`. Used as an interface or mixin class.
  """
  @abstractmethod
  def create(self) -> SupportsPoints: ...


if __name__ == "__main__":
  pass
