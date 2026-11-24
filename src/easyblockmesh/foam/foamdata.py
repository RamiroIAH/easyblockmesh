from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

import easyblockmesh.core.geometry as geom
import easyblockmesh.ebtyping.ebtypes as ebt
from easyblockmesh.core import addressing
from easyblockmesh.foam import edges, grading
from easyblockmesh.foam.blockmeshutil import ProjectToken


@dataclass(slots=True)
class ProjectionData:
  """
  Handle projections for 2D/3D geometry.
  """
  node_projections: dict[ProjectToken, list[ebt.NDElements]] = field(default_factory=dict)
  wire_projections: dict[ProjectToken, list[ebt.NDElements]] = field(default_factory=dict)
  quad_projections: dict[ProjectToken, list[ebt.NDElements]] = field(default_factory=dict)

  def add_nodes(
      self,
      nodes: ebt.NDElements,
      name_1: str,
      name_2: str | None = None
  ) -> Self:
    """
    Project nodes by adding the target node elements.
    """
    new_token = ProjectToken(name_1, name_2)
    self.node_projections.setdefault(new_token, []).append(nodes)
    return self

  def add_wires(
      self,
      wires: ebt.NDElements,
      name_1: str,
      name_2: str | None = None
  ) -> Self:
    """
    Project wires by adding the target wire elements.
    """
    new_token = ProjectToken(name_1, name_2)
    self.wire_projections.setdefault(new_token, []).append(wires)
    return self

  def add_quads(
      self,
      quads: ebt.NDElements,
      name: str
  ) -> Self:
    """
    Project quads by adding the target quad elements.
    """
    new_token = ProjectToken(name)
    self.quad_projections.setdefault(new_token, []).append(quads)
    return self

  def clear(
      self,
      *,
      nodes: bool = True,
      wires: bool = True,
      quads: bool = True
  ) -> Self:
    """
    Clear all projections.
    """
    if nodes:
      self.node_projections.clear()
    if wires:
      self.wire_projections.clear()
    if quads:
      self.quad_projections.clear()
    return self

  def get_projections(
      self,
      name_1: str,
      name_2: str | None = None
  ) -> dict[str, list[ebt.NDIndices]]:
    """
    Get a dictionary with keys ("nodes", "wires", "faces") containing found projections using the target token.
    """
    query_token = ProjectToken(name_1, name_2)
    proj_db = {
      "nodes":[],
      "wires":[],
      "faces":[]
    }
    nodes = self.node_projections
    wires = self.wire_projections
    quads = self.quad_projections
    for proj_type, _dict in zip(proj_db.keys(), (nodes, wires, quads), strict=True):
      found_match = _dict.get(query_token, [])
      proj_db[proj_type].extend(found_match)

    return proj_db

  def pop_projections(self, name_1: str, name_2: str|None=None) -> tuple[list[ebt.NDElements]]:
    """
    Remove elements and return a dictionary with keys ("nodes", "wires", "faces")
    containing removed projections using the target token.
    """
    query_token = ProjectToken(name_1, name_2)
    proj_db = {
      "nodes":[],
      "wires":[],
      "faces":[]
    }
    nodes = self.node_projections
    wires = self.wire_projections
    quads = self.quad_projections
    for proj_type, _dict in zip(proj_db.keys(), (nodes, wires, quads), strict=True):
      found_match = _dict.pop(query_token, [])
      proj_db[proj_type].extend(found_match)
    return proj_db


Grader = Callable[["FoamData"], Iterator[grading.GradingBundle]]
"""
A grader takes in a target `FoamData` object and inserts
grading bundles using the target's data. Useful for defining
custom grading pipelines.
"""


EdgeMap = addressing.WireMap[edges.Edge]
GradingMap = addressing.WireMap[grading.GradingBundle]

@dataclass(slots=True)
class FoamData(ABC):
  """
  Base class for mesh components. Used as a mixin class.
  """
  edge_map: EdgeMap = field(default_factory=addressing.WireMap[edges.Edge])
  grading_map: GradingMap = field(default_factory=addressing.WireMap[grading.GradingBundle])
  projections: ProjectionData = field(default_factory=ProjectionData, init=False)

  @abstractmethod
  def boundary(self, label: str) -> ebt.NDElements:
    """
    Return the target boundary elements.
    """
    ...

  @abstractmethod
  def connectivity(self) -> ebt.NDElements:
    """
    Return the object's element connectivity.
    """
    ...

  @abstractmethod
  def project_boundary(
    self,
    label: str,
    name_1: str,
    name_2: str | None = None
  ):
    """
    Project the boundary elements to the target geometries.
    """
    ...

  def define_edge(
      self,
      edge: edges.Edge,
      element_id: ebt.ElementIndex = 0,
      corner_id: ebt.CornerIndex = 0,
      *,
      keep: bool = True
  ) -> edges.Edge:
    """
    Add an edge to the geometry.
    """
    return self.edge_map.define(
      edge,
      element_id,
      corner_id,
      keep=keep
    )

  def create_edge(
      self,
      edge_type: str,
      element_id: ebt.ElementIndex = 0,
      corner_id: ebt.CornerIndex = 0,
      *,
      keep: bool = True,
      **type_kw: ArrayLike | str
  ) -> edges.Edge:
    """
    Create an edge and add it to the geometry.
    For more info on the edge factory see `easyblockmesh.foam.edges.make_edge()`.
    """
    edge = edges.make_edge(edge_type, **type_kw)
    return self.edge_map.define(
      edge,
      element_id,
      corner_id,
      keep=keep
    )

  def define_grading(
      self,
      split_count: int = 1,
      expansion: grading.GradingDescriptor = 1.0,
      element_id: ebt.ElementIndex = 0,
      corner_id: ebt.CornerIndex = 0,
      *,
      keep: bool = True,
      propagate: bool = True
  ) -> grading.GradingBundle:
    """
    Add an grading bundle to the geometry.
    """
    return self.grading_map.define(
      grading.GradingBundle(split_count, expansion),
      element_id,
      corner_id,
      keep=keep,
      propagate=propagate
    )

  def grade_path(
      self,
      path: str,
      split_count: int = 1,
      expansion: grading.GradingDescriptor = 1.0,
      *,
      keep: bool = True,
      propagate: bool = True
  ) -> grading.GradingBundle:
    """
    Uniformly grade a wire path with a grading bundle.
    """
    bundle = grading.GradingBundle(split_count, expansion)
    bundle.instruction.set_propagation(keep, propagate)
    return self.grading_map.set_uniform(path, bundle)

  def apply_grader(self, grader: Grader):
    """
    Evaluate grader using `Self` and add the generated grading bundles to the geometry.
    """
    for bundle in grader(self):
      self.grading_map.define(
        bundle,
        bundle.instruction.element_id,
        bundle.instruction.corner_id,
        keep=bundle.instruction.keep,
        propagate=bundle.instruction.propagate
      )


EdgeDatabase = dict[ebt.Wire, edges.Edge]
GradingDatabase = dict[ebt.Wire, grading.GradingBundle]
PropagationSet = set[ebt.WireAddress]
ZoneLabels = tuple[str]

@dataclass
class BlockData(geom.Composite):
  """Data class that bridges geometry data to block data for final meshing.

  Parameters
  ----------
  points : ndarray
      Array of points (N, 3).
  hex_connect: ndarray
      Array of hex elements (B, 8).
  edge_database: dict
      Dictionary containing entries with (start, end) node tuples as keys and `Edge` as values.
  grading_database: dict
      Dictionary containing entries with (start, end) node tuples as keys and `GradingBundle` as values.
  boundary_faces: dict
      Dictionary with boundary patch names as keys and array of face elements (N, 4) as values.
  internal_faces: dict
      Dictionary with internal patch names as keys and array of face elements (N, 4) as values.
  cell_zones: tuple
      Tuple of strings containing cell zone labels.
  zone_tags: ndarray
      Array containing zone label indices (B,).
  projection_labels: tuple
      Tuple of FoamProjectToken geometry labels.
  projected_nodes: ndarray
      Array containing vertex projection label indices (N,).
  projected_faces: ndarray
      Array containing face projection label indices (N,).
  masked_blocks: ndarray
      Array mask to exclude/include blocks in the mesh (B,).
  """
  points: NDArray[np.floating]
  hex_connect: ebt.NDElements
  edge_database: EdgeDatabase = field(default_factory=dict)
  grading_database: GradingDatabase = field(default_factory=dict)

  boundary_faces: ebt.LabeledElements = field(default_factory=dict)
  internal_faces: ebt.LabeledElements = field(default_factory=dict)

  cell_zones: ZoneLabels = field(default_factory=tuple)
  zone_tags: ebt.NDIndices = field(default_factory=list)

  projection_labels: tuple[ProjectToken] = field(default_factory=tuple)
  projected_nodes: ebt.NDIndices = field(default_factory=list)
  projected_faces: ebt.NDIndices = field(default_factory=list)

  masked_blocks: ebt.NDIndices = field(default_factory=list)

  # Debugging
  geom_tracers: tuple[tuple[str]] = field(default_factory=tuple)
  block_2_tracer: ebt.NDIndices = field(default_factory=list)

  def __post_init__(self):
    super().__init__(self.points.reshape(-1, 3))

  @property
  def parts(self) -> Iterator[edges.Edge]:
    yield from self.edge_database.values()

  def __repr__(self) -> str:
    num_blocks = len(self.hex_connect)
    num_points = len(self.points)
    num_edges = len(self.edge_database)
    boundary_patches = tuple(self.boundary_faces.keys())
    internal_patches = tuple(self.internal_faces.keys())
    zones = self.cell_zones
    parts = (
      f"{num_blocks=}",
      f"{num_points=}",
      f"{num_edges=}",
      f"{boundary_patches=}",
      f"{internal_patches=}",
      f"{zones=}"
    )
    return f"{self.__class__.__qualname__}({', '.join(parts)})"


if __name__ == "__main__":
  pass
