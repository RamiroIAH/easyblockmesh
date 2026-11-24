"""
A face plane represents a collection of quadrilateral faces in 3D-space.
"""
from collections.abc import Callable, Iterator
from copy import deepcopy
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

import easyblockmesh.core.geometry as geom
import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.core import addressing
from easyblockmesh.create.createutil import validate_type
from easyblockmesh.foam import edges, grading
from easyblockmesh.foam.foamdata import EdgeMap, FoamData, GradingMap
from easyblockmesh.settings import config


class FacePlane(geom.Composite, FoamData):
  """
  Represents a collection of quadrilateral faces in 3D-space.
  """
  def __init__(
      self,
      points: ArrayLike,
      quads: addressing.QuadMap,
      edge_map: EdgeMap | None = None,
      grading_map: GradingMap | None = None,
      name: str | None = None
  ):
    edge_map = edge_map if edge_map is not None else addressing.WireMap[edges.Edge]()
    grading_map = grading_map if grading_map is not None else addressing.WireMap[grading.GradingBundle]()

    validate_type(quads, addressing.QuadMap)
    validate_type(edge_map, addressing.WireMap)
    validate_type(grading_map, addressing.WireMap)

    pts = f.array_3d(points, config.dtype_float).reshape(-1, 3)
    num_nodes = quads.num_nodes
    num_points = len(pts)
    if num_points != num_nodes:
      msg = f"Number of points does not match number of nodes. {num_points} != {num_nodes}"
      raise ValueError(msg)

    super().__init__(pts)
    FoamData.__init__(self, edge_map, grading_map)
    self.quads = quads
    self.patch_name = name

  def boundary(self, label: str) -> ebt.NDElements | None:
    return self.quads.boundary.get(label)

  def connectivity(self) -> ebt.NDElements:
    return self.quads.quad_connect

  def project_boundary(
      self,
      label: str,
      name_1: str,
      name_2: str | None = None,
      *,
      nodes: bool = True,
      wires: bool = True,
  ):
    """
    Project the boundary element set. Optionally choose between nodes, wires or both
    """
    bnd_wires = self.boundary(label)
    if bnd_wires is None:
      return
    if nodes:
      bnd_nodes = np.unique(bnd_wires)
      self.projections.add_nodes(bnd_nodes, name_1, name_2)
    if wires:
      self.projections.add_wires(bnd_wires, name_1, name_2)

  def set_patch_name(self, patch_name: str) -> Self:
    """
    Set the plane's patch name. Used to set boundary faces on the final mesh.
    """
    self.patch_name = str(patch_name)
    return self

  def normal(self) -> NDArray:
    """
    Calculate the normal of this face using the average from individual quad normals.
    """
    return f.avgnormal_batched(self.points[self.connectivity()])

  def copy(
      self,
      *,
      keep_name: bool = True,
      keep_label: bool = False
  ) -> Self:
    cpy = deepcopy(self)
    if not keep_name:
      cpy.patch_name = None
    if not keep_label:
      cpy.label = None
    return cpy

  @property
  def parts(self) -> Iterator[edges.Edge]:
    yield from (x for x in self.edge_map.yield_all() if isinstance(x, edges.Edge))

  def __repr__(self) -> str:
    num_points = self.num_points
    quad_map = self.quads.__repr__()
    edge_map = self.grading_map.__repr__()
    grading_map = self.grading_map.__repr__()
    patch_name = self.patch_name
    return f"{self.__class__.__qualname__}({num_points=}, {quad_map=}, {edge_map=}, {grading_map=}, {patch_name=})"


PointFactory = Callable[[], NDArray]
QuadMapFactory = Callable[[], addressing.QuadMap]
PathsFactory = Callable[[], ebt.LabeledIndices]
EdgeIterator = Iterator[edges.Edge]

def face_plane_factory(
    *,
    point_factory: PointFactory,
    quad_map_factory: QuadMapFactory,
    edge_paths: PathsFactory | None = None,
    grading_paths: PathsFactory | None = None,
    edge_iterator: EdgeIterator | None = None,
    label: str | None = None
) -> FacePlane:
  """
  Build a face plane using factory functions.
  """
  points = point_factory()
  quads = quad_map_factory()
  fp = FacePlane(points, quads)

  def inject_paths(wire_map: addressing.WireMap, factory: PathsFactory | None):
    if not callable(factory):
      return

    for path_label, path in factory().items():
      wire_map.create_path(path_label, path)

  inject_paths(fp.edge_map, edge_paths)
  inject_paths(fp.grading_map, grading_paths)

  if edge_iterator is not None:
    for edge in edge_iterator:
      if not edge.instruction.is_valid():
        continue
      fp.edge_map.instructions[edge.instruction.wire_address()] = edge

  if label is not None:
    fp.set_label(label)
    fp.quads.set_label(label)
    fp.edge_map.set_label(label)
    fp.grading_map.set_label(label)

  return fp

if __name__ == "__main__":
  pass
