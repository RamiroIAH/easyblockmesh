"""
Single element geometry structures.
"""
import numpy as np
from numpy.typing import ArrayLike

import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.core import addressing
from easyblockmesh.create.faceplane import FacePlane, face_plane_factory
from easyblockmesh.create.facestack import FaceStack
from easyblockmesh.settings import config


def block_quad_map() -> addressing.QuadMap:
  """
  Standard single-block quad map.
  """
  quad = np.array([[0,1,2,3]], config.dtype_int)
  bnd = {
    "front":np.array([[0,1]], config.dtype_int),
    "right":np.array([[1,2]], config.dtype_int),
    "back":np.array([[3,2]], config.dtype_int),
    "left":np.array([[0,3]], config.dtype_int)
  }
  return addressing.QuadMap(quad, bnd)


def block_wire_paths() -> ebt.LabeledIndices:
  """
  Standard single-block wire map.
  """
  return {
    "front":np.array([[0,0]], config.dtype_int),
    "right":np.array([[0,1]], config.dtype_int),
    "back":np.array([[0,2]], config.dtype_int),
    "left":np.array([[0,3]], config.dtype_int)
  }


def face(quad_points: ArrayLike) -> FacePlane:
  """
  A single quadrilateral face.
  """
  face0 = face_plane_factory(
    point_factory=lambda: f.array_3d(quad_points).reshape(-1, 3),
    quad_map_factory=block_quad_map,
    edge_paths=block_wire_paths,
    grading_paths=block_wire_paths,
    label="single_quad"
  )
  return face0


def block(hex_points: ArrayLike) -> FaceStack:
  """
  A single hexahedral block.
  """
  pts = f.array_3d(hex_points, config.dtype_float).reshape(8,3)
  bottom = face(pts[[0,1,2,3]])
  top = face(pts[[4,5,6,7]])
  return FaceStack(
    bottom,
    top,
    bottom.edge_map.copy(),
    bottom.grading_map.copy()
  ).set_label("single_block")


if __name__ == "__main__":
  pass




