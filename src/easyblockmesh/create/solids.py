from collections.abc import Callable
from typing import Unpack

import numpy as np
from numpy.typing import ArrayLike

import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.transform.transform_3d as t3d
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.create.createutil import get_alignment
from easyblockmesh.create.faceplane import FacePlane
from easyblockmesh.create.facestack import FaceStack, check_stack_topology
from easyblockmesh.foam import edges


def extrude(
    base: FacePlane,
    distance: ebt.Scalar = 1.0,
    direction: ArrayLike = None
) -> FaceStack:
  """
  Extrude a face plane by the target distance along a direction.
  """
  n0 = float(distance) * f.unit(f.array_3d(direction or base.normal()).reshape(3), check_norm=True)
  p0 = base
  p1 = base.copy().translate(n0)
  return FaceStack(p0, p1)


def revolve(
    base: FacePlane,
    angle_deg: ebt.Scalar,
    axis: ArrayLike,
    origin: ArrayLike,
) -> FaceStack:
  """
  Revolve a face plane by around the target axis and origin.
  """
  c0 = base.centroid()
  c1 = t3d.rotate(base.centroid(), 0.1*angle_deg, axis, origin)
  n0 = base.normal()
  cs_pts = t3d.rotate(base.points, angle_deg * 0.5, axis, origin)[np.newaxis,...]
  orient = get_alignment(n0, c0, c1)
  p0p1 = (base, base.copy().rotate(angle_deg, axis, origin))
  if orient < 0:
    p0p1 = (p0p1[1], p0p1[0])
  p0, p1 = p0p1
  stack = FaceStack(p0, p1, auto_align=False)
  stack.add_cross_sections(cs_pts, edges.Arc)
  return stack


def sweep(
    base: FacePlane,
    rail_points: ArrayLike,
    c0: ArrayLike | None = None,
    *,
    snap_rail: bool = True,
    edge_cls: type[edges.Edge] = edges.Spline,
    **rmf_section_args: Unpack[f.RmfSectionArgs]
) -> FaceStack:
  """
  Sweep a face plane along the target rail points. Optionally provide a centroid to snap the rail
  if the `snap_rail` parameter is true.
  """
  rp = f.array_3d(rail_points)
  c0 = base.centroid()
  rs = rp + (c0 - rp[0])
  St = f.parametrize_curve(rs)
  n0 = base.normal()
  c1 = St(0.1)
  orient = get_alignment(n0, c0, c1)
  p0 = base.copy()
  p1 = base.copy()

  rmf_pts, rmf = f.rmf_sections(
    p0.points,
    rp,
    n0,
    centroid_ref=c0,
    snap_rail=snap_rail,
    **rmf_section_args
  )

  p0.points = rmf_pts[0]
  p1.points = rmf_pts[-1]

  if p0.has_part_points() > 0:
    rmf_edges, _ = f.rmf_sections(
      p0.part_points,
      rp,
      n0,
      centroid_ref=c0,
      snap_rail=snap_rail,
      with_frames=rmf
    )
    p0.part_points = rmf_edges[0]
    p1.part_points = rmf_edges[-1]

  p0p1 = (p0, p1)
  if orient < 0:
    p0p1 = (p0p1[1], p0p1[0])
  p0, p1 = p0p1
  stack = FaceStack(p0, p1, auto_align=False)
  stack.add_cross_sections(rmf_pts[1:-1], edge_cls)
  return stack


Lofter = Callable[[FacePlane, FacePlane], ebt.ParametricSpace]

def loft(
    base: FacePlane,
    target: FacePlane,
    *,
    add_cross_sections: bool = True,
    rho: int | ebt.Parameter = 25,
    edge_cls: type[edges.Edge] = edges.Spline,
    lofter: Lofter | None = None,
) -> FaceStack:
  """
  Loft two face planes using a lofting function. If `add_cross_sections` is true, use the provided lofting
  function to smoothly loft the planes. By default `easyblockmesh.util.mathfuncs.hermite()` is used
  as the lofting function.
  """
  check_stack_topology(target, base)
  if not add_cross_sections:
    return FaceStack(base, target)

  n0 = base.normal()
  n1 = target.normal()
  loft_func = None
  if lofter is None:
    def hermite_loft(fp0: FacePlane, fp1: FacePlane) -> ebt.ParametricSpace:
      return f.hermite(
        fp0.points,
        fp1.points,
        n0,
        n1
      )
    loft_func = hermite_loft
  else:
    loft_func = lofter

  if not callable(loft_func):
    raise TypeError("Loft function is not callable.")

  Pt = loft_func(base, target)
  rhoL = f.densify_parameter(0.0, 1.0, rho)
  cs_pts = Pt(rhoL[1:-1])
  c0 = base.centroid()
  c1 = f.centroid(Pt(0.1).reshape(-1,3))
  orient = get_alignment(n0, c0, c1)
  p0, p1 = base, target
  if orient < 0:
    rhoL = rhoL[::-1]
    p0, p1 = target, base
  stack = FaceStack(p0, p1, auto_align=False)
  stack.add_cross_sections(cs_pts, edge_cls)
  return stack


if __name__ == "__main__":
  pass
