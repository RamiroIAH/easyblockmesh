"""
Contains implementations inspired on the original OpenFOAM's grading descriptors.
"""
from enum import StrEnum
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

import easyblockmesh.core.geometry as geom
import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.core.addressing import SupportsWireInstruction, WireInstruction
from easyblockmesh.foam.blockmeshutil import ProjectToken, format_edge
from easyblockmesh.foam.foamobject import FoamObject
from easyblockmesh.settings import config


# Edge types
class EdgeType(StrEnum):
  """Str enum for valid edge types"""
  LINE = "line"
  ARC  = "arc"
  POLY = "polyline"
  SPLINE = "spline"
  BSPLINE = "bspline"

LINE = EdgeType.LINE
ARC = EdgeType.ARC
POLY_LINE = EdgeType.POLY
SPLINE = EdgeType.SPLINE
BSPLINE = EdgeType.BSPLINE


class Edge(geom.Geometry, FoamObject, SupportsWireInstruction):
  """
  Defines curved or specialized edges (arc, spline, polyLine, etc.) between vertices.
  """
  edge_type : EdgeType = POLY_LINE
  def __init__(
      self,
      points: ArrayLike | None = None,
      name: str | None = None,
  ):
    if points is None:
      points = []

    pts = f.array_3d(points, config.dtype_float).reshape(-1, 3)
    super().__init__(pts)
    self.name = str(name) if name is not None else None
    self.instruction = WireInstruction()
    self.projections = ProjectToken()

  def project(
      self,
      name_1: str,
      name_2: str | None = None
  ) -> Self:
    """
    Project the edge to the provided searchable geometry names.
    """
    self.projections.set_geometries(name_1, name_2)
    return self

  def foam_repr(
      self,
      wire_override: ebt.Wire | None = None,
      options: str | None = None
  ) -> str:
    ins = self.instruction
    if wire_override is not None:
      start, end = wire_override
      ins = WireInstruction().set_wire(start, end)
    return format_edge(
      self.edge_type,
      ins.wire,
      options,
      self.points,
      self.name,
      self.projections
    )

  def __repr__(self) -> str:
    return f"{self.__class__.__qualname__}(num_points={self.num_points})"


class Line(Edge):
  """
  A line between two points.
  """
  edge_type = LINE

  def __init__(
      self,
      name: str | None = None,
  ):
    super().__init__(
      points=None,
      name=name,
    )


class Arc(Edge):
  """
  Three point arc.
  """
  edge_type = ARC

  def __init__(
      self,
      midpoint: ArrayLike,
      name: str | None = None,
  ):
    mid = f.array_3d(midpoint, config.dtype_float).reshape(-1,3)
    super().__init__(
      points=mid,
      name=name,
    )


class OriginArc(Arc):
  """
  Arc defined by an origin and two radius points.
  """
  def __init__(
      self,
      origin: ArrayLike,
      name: str | None = None,
  ):
    orig = f.array_3d(origin, config.dtype_float).reshape(-1,3)
    super().__init__(
      midpoint=orig,
      name=name,
    )

  def foam_repr(
      self,
      wire_override: ebt.Wire | None = None
  ) -> str:
    options = "origin"
    return super().foam_repr(wire_override, options)


class DirectionArc(Arc):
  """Arc defined by degrees and direction (normal) vector."""
  def __init__(
      self,
      normal: ArrayLike,
      degrees: ebt.Scalar,
      name: str | None = None,
  ):
    n0 = f.array_3d(normal, config.dtype_float).reshape(1,3)
    deg = float(degrees)
    super().__init__(
      midpoint=n0,
      name=name,
    )

    self.degrees = deg

  def foam_repr(
      self,
      wire_override: ebt.Wire | None = None
  ) -> str:
    options = str(float(self.degrees))
    return super().foam_repr(wire_override, options)


class Spline(Edge):
  """
  Spline defined by a collection of points.
  """
  edge_type = SPLINE

class PolyLine(Edge):
  """
  Multiple lines defined by a collection of points.
  """
  edge_type = POLY_LINE

class BSpline(Edge):
  """
  B-Spline defined by a collection of points.
  """
  edge_type = BSPLINE


# Factory for user functions
def make_edge(
    edge_type: str,
    **type_kw: ArrayLike | str,
) -> Edge:
  """
  Make an edge using a edge type and the type arguments. Current available factories include:
    - line
    - arc
    - origin_arc
    - direction_arc
    - spline
    - polyline
    - bspline
  """
  dispatcher: dict[str, type[Edge]] = {
    "line": Line,
    "arc" : Arc,
    "origin_arc": OriginArc,
    "direction_arc": DirectionArc,
    "spline": Spline,
    "polyline": PolyLine,
    "bspline": BSpline
  }
  type_ = edge_type.lower()
  cls = dispatcher.get(type_)
  if cls is None:
    msg = f"Cannot choose edge type from input {type_}. Valid inputs: {tuple(dispatcher.keys())}"
    raise ValueError(msg)

  return cls(**type_kw)


def to_midpoint_arc(
    arc: Arc | OriginArc | DirectionArc,
    start_point: ArrayLike,
    end_point: ArrayLike
) -> Arc:
  """
  Convert any of the `Arc`, `OriginArc` and `DirectionArc` implementations to a common `Arc`.
  """
  if arc.__class__ == Arc:
    return arc

  if arc.__class__ == OriginArc:
    mid_point = f.midpoint_from_origin(start_point, end_point, arc.points)
  elif arc.__class__ == DirectionArc:
    mid_point = f.midpoint_from_normal_angle(start_point, end_point, arc.points, arc.degrees)
  else:
    msg = f"Expected types Arc, OriginArc or DirectionArc, got {type(arc).__qualname__}"
    raise TypeError(msg)

  return Arc(mid_point, arc.name)


def parametrize_edge(
    edge: Edge,
    start_point: ArrayLike,
    end_point: ArrayLike,
) -> ebt.ParametricSpace:
  """
  Return a parametric function of the edge in [0,1].
  """

  p0 = f.array_3d(start_point, config.dtype_float).reshape(3)
  p1 = f.array_3d(end_point, config.dtype_float).reshape(3)
  if edge.edge_type == LINE:
    return f.lerp(p0, p1)

  if edge.edge_type == ARC:
    mid_point_arc = to_midpoint_arc(edge, p0, p1)
    return f.arc_from_midpoint(p0, p1, mid_point_arc.points)

  if edge.edge_type == POLY_LINE:
    return f.parametrize_curve(np.vstack((p0, edge.points, p1)))

  if edge.edge_type == BSPLINE:
    return f.bspline(edge.points)

  return f.parametrize_curve(edge.points, interp_kind="cubic")


def edge_arc_length(
  edge: Edge,
  start_point: ArrayLike,
  end_point: ArrayLike,
  ds: float = 1e-3
) -> ebt.ParametricSpace:
  """
  Return the edge's arc length parametric function.
  """
  ds = max(config.vsmall, ds)
  Pt = parametrize_edge(edge, start_point, end_point)
  num_pts = max(2, int(1 / ds))
  cum_ds = f.linspace01(num_pts, config.dtype_float)
  pts = Pt(cum_ds).astype(config.dtype_float)
  cum_arc_length = f.cumulative_arc_length(pts)
  def arc_length(t: ebt.Parameter) -> NDArray:
    t = f.curate_parameter(t)
    return np.interp(t, cum_ds, cum_arc_length)
  return arc_length


if __name__ == "__main__":
  pass
