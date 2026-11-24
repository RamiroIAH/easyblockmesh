"""
Create O-grid circular structures.
"""
from collections.abc import Iterator
from typing import Literal

import numpy as np
from numpy.typing import NDArray

import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.core import addressing
from easyblockmesh.create.createutil import validate_radiuses
from easyblockmesh.create.faceplane import FacePlane, face_plane_factory
from easyblockmesh.foam import edges
from easyblockmesh.settings import config

OGRID_CORE_IDS = (0, 1, 2, 3)
OGRID_SHELL_IDS = (4, 5, 6, 7, 8, 9, 10, 11)


# @RamiroIAH: Perhaps change the logic to a pattern to allow varying core block count
def ogrid_four_core_points(
    radius_outer: ebt.Scalar = 1,
    radius_inner: ebt.Scalar = 0.5,
    ortho_param: float = 0.5
) -> NDArray:
  """
  OGrid layout points.
  """
  ro, ri = validate_radiuses(radius_outer, radius_inner)
  ortho_param_valid = ortho_param >= 0 and ortho_param <= 1.0
  if not ortho_param_valid:
    raise ValueError("Orthogonality parameter must be in the range [0.0, 1.0]")

  # Core #
  C = ri * ((2.0 ** 0.5) * 0.5) # Core half side length r * cos(45) (degrees)
  Ci = min(C + (ri - C) * ortho_param, C + (ro - ri)) # Interpolation for core

  center = np.array([0 ,0 ,0], dtype=config.dtype_float)
  # Starting theta = 0 CCW
  core = np.array([
    [Ci, 0, 0],
    [C, C, 0],
    [0, Ci, 0],
    [-C, C, 0],
    [-Ci, 0, 0],
    [-C, -C, 0],
    [0, -Ci, 0],
    [C, -C, 0]
  ], dtype=config.dtype_float)

  numel_theta = 8

  # Starting from theta = 0 CCW
  t = np.linspace(0, 1, num=numel_theta, endpoint=False)
  circ_ft = f.circle_ft(ro)
  shell = circ_ft(t).astype(config.dtype_float)
  points =  np.vstack((center, core, shell))
  return points


def ogrid_four_core_arcs(
    radius_outer: ebt.Scalar = 1.0,
    arc_type: Literal["midpoint", "origin"] = "origin"
) -> Iterator[edges.Edge]:
  """
  Yield four-core O-grid arc edges.
  """
  ro, _ = validate_radiuses(radius_outer, radius_outer * 0.5)
  numel_theta = 8

  arc_type = arc_type.lower()
  if arc_type == "midpoint":
    # Starting from theta = 0 CCW
    t = np.linspace(0, 1, num=numel_theta, endpoint=False)
    circ_ft = f.circle_ft(ro)
    dt = 1.0 / numel_theta
    t_midpoints = t + dt * 0.5
    interp_points = circ_ft(t_midpoints).astype(config.dtype_float)
    arcs = [edges.Arc(mp) for mp in interp_points]
  elif arc_type == "origin":
    arcs = [edges.OriginArc(f.ZERO_VECTOR) for _ in range(numel_theta)]

  else:
    raise ValueError("Invalid arc type. Please select from 'midpoint' or 'origin'.")

  corner_id = 1
  for shell_id, arc in zip(OGRID_SHELL_IDS, arcs, strict=True):
    arc.set_instruction(shell_id, corner_id)
    yield arc


def ogrid_four_core_quad_map() -> addressing.QuadMap:
  """
  Create an four-core O-grid quad map.
  """
  # Quads defined CCW starting from the core then the shell
  quads = np.array([
    # Core
    [0, 1, 2, 3],
    [0, 3, 4, 5],
    [7, 0, 5, 6],
    [8, 1, 0, 7],

    # Shell
    [1, 9, 10, 2],
    [2, 10, 11, 3],
    [3, 11, 12, 4],
    [4, 12, 13, 5],
    [5, 13, 14, 6],
    [6, 14, 15, 7],
    [7, 15, 16, 8],
    [8, 16, 9, 1]
  ], dtype=config.dtype_int)
  shell_quads = quads[4:]
  circ_lines = shell_quads[:,[1,2]]
  return addressing.QuadMap(
    quad_connect=quads,
    boundary={"outer_circ": circ_lines},
  )


def ogrid_four_core_wire_paths() -> ebt.LabeledIndices:
  """
  Create a four-core O-grid wire map.
  """
  quad_ids = np.array(OGRID_SHELL_IDS, dtype=config.dtype_int)
  radial_corners = np.zeros_like(quad_ids, dtype=config.dtype_int)
  tangential_corners = np.ones_like(quad_ids, dtype=config.dtype_int)
  tangential_addr = np.column_stack((quad_ids, tangential_corners))
  radial_addr = np.column_stack((quad_ids, radial_corners))

  wire_paths = {"theta": tangential_addr, "r": radial_addr}
  return wire_paths


def ogrid_four_core(
    radius_outer: ebt.Scalar = 1,
    radius_inner: ebt.Scalar = 0.5,
    *,
    ortho_param: float = 0.5,
    arc_type: Literal["midpoint", "origin"] = "origin"
) -> FacePlane:
  """
  An four-core O-grid structure.
  """
  points = ogrid_four_core_points(radius_outer, radius_inner, ortho_param)
  edge_iter = ogrid_four_core_arcs(radius_outer, arc_type)
  ogrid = face_plane_factory(
    point_factory=lambda: points,
    quad_map_factory=ogrid_four_core_quad_map,
    edge_paths=ogrid_four_core_wire_paths,
    grading_paths=ogrid_four_core_wire_paths,
    edge_iterator=edge_iter,
    label="ogrid_four_core"
  )

  return ogrid




if __name__ == "__main__":
  pass
