"""
A face stack is composed of a face plane pair with similar topological features.
"""
from collections.abc import Iterator
from copy import deepcopy
from itertools import chain
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

import easyblockmesh.core.elements as elem
import easyblockmesh.core.geometry as geom
import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.ebtyping.exceptions as ebe
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.core import addressing
from easyblockmesh.create.createutil import get_alignment, validate_type
from easyblockmesh.create.faceplane import FacePlane
from easyblockmesh.foam import edges, grading
from easyblockmesh.foam.foamdata import EdgeMap, FoamData, GradingMap
from easyblockmesh.settings import config
from easyblockmesh.util import indexers


def check_stack_topology(plane: FacePlane, against: FacePlane):
  """
  Checks topology across face planes
  """
  ref_nodes = against.quads.num_nodes
  ref_quads = against.quads.num_quads
  if (plane.quads.num_nodes != ref_nodes) or (plane.quads.num_quads != ref_quads):
    msg = (
      "Cannot stack planes with different node or quad count:",
      f"Expected node count: {ref_nodes}",
      f"Expected quad count: {ref_quads}",
      f"Plane at has {plane.quads.num_nodes} nodes and {plane.quads.num_quads} quads"
    )
    raise ebe.TopologyError("\n".join(msg))


class CrossSections(geom.Geometry):
  """
  Store cross section point data as an (M, N, 3) array.
  """
  def __init__(
      self,
      cs_points: ArrayLike,
      quads: addressing.QuadMap | None = None,
      edge_cls: type[edges.Edge] = edges.Spline
  ):
    pts = f.array_3d(cs_points, config.dtype_float)
    target_dim = 3
    if pts.ndim != target_dim:
      msg = f"Expected array with shape (M, N, 3), got {pts.shape}"
      raise ValueError(msg)

    super().__init__(pts.reshape(-1, 3))
    self.cs_shape = pts.shape
    self.quads = quads
    self.edge_cls = edge_cls

  def parametrization(
      self,
      interp_kind: f.InterpTypes = "linear"
  ) -> ebt.ParametricSpace:
    """
    Compute the cross sectional data parametrization by interpolation.
    """
    return f.interpolate_cross_sections(self.cs_points, interp_kind)

  def resampled(
      self,
      num_sections: int,
      interp_kind: f.InterpTypes = "linear"
  ) -> "CrossSections":
    """
    Return a `CrossSections` object with resampled cross sectional points.
    """
    t = f.linspace01(num_sections, config.dtype_float)
    new_cs = self.parametrization(interp_kind)(t)
    return CrossSections(new_cs, self.quads, self.edge_cls)

  def as_side_edges(
      self,
      node_ids: ebt.NDElements
  ) -> Iterator[edges.Edge]:
    """
    Generate edges using the cross sections points. For the cross sectional data with shape
    (M, N, 3), edge at node `n` is extracted by indexing the second axis (`[:, n, :]`).
    """
    nodes = elem.asndelements(node_ids, config.dtype_int).flatten()
    add_ins = self.quads is not None
    if add_ins:
      addrs = addressing.node_to_address(node_ids, self.quads.quad_connect)

    Nnodes = len(nodes)
    cs_points = self.cs_points
    for node_idx in range(Nnodes):
      points = cs_points[:, nodes[node_idx], :].copy()
      edge = self.edge_cls(points)
      if add_ins:
        addr = addrs[node_idx]
        element_id, corner_id = int(addr[0]), int(addr[1])
        edge.set_instruction(element_id, corner_id)
      yield edge

  @property
  def num_sections(self) -> int:
    return self.cs_shape[0]

  @property
  def num_section_points(self) -> int:
    return self.cs_shape[1]

  @property
  def cs_points(self) -> NDArray:
    return self.points.reshape(self.cs_shape)

  def __repr__(self) -> str:
    return f"{self.__class__.__qualname__}(num_sections={self.num_sections}, num_section_points={self.num_section_points})"


class FaceStack(FoamData, geom.CompositeMixin):
  """
  A face stack is composed of a face plane pair with similar topological features.
  """
  def __init__(
      self,
      bottom: FacePlane,
      top: FacePlane,
      edge_map: EdgeMap | None = None,
      grading_map: GradingMap | None = None,
      cell_zone: str | None = None,
      *,
      auto_align: bool = True,
  ):
    edge_map = edge_map if edge_map is not None else addressing.WireMap[edges.Edge]()
    grading_map = grading_map if grading_map is not None else addressing.WireMap[grading.GradingBundle]()

    validate_type(bottom, FacePlane)
    validate_type(top, FacePlane)
    validate_type(edge_map, addressing.WireMap)
    validate_type(grading_map, addressing.WireMap)

    try:
      check_stack_topology(top, bottom)
    except ebe.TopologyError as err:
      raise ebe.TopologyError("Detected topology error when attempting to stack planes") from err

    p0p1 = (bottom, top)
    if auto_align:
      n0 = bottom.normal()
      c0 = bottom.centroid()
      c1 = top.centroid()
      dot = get_alignment(n0, c0, c1)
      if dot < 0:
        p0p1 = (p0p1[1], p0p1[0])
    p0, p1 = p0p1

    self.bottom = p0
    self.top = p1
    self.cross_sections: CrossSections | None = None
    self.cell_zone = str(cell_zone) if cell_zone is not None else None
    self.masked_blocks: list[ebt.NDIndices] = []
    super().__init__(edge_map, grading_map)
    geom.CompositeMixin.__init__(self)

  def connectivity(self) -> ebt.NDElements:
    layers = elem.assemble_hex_layers((self.bottom.connectivity(), self.top.connectivity()))
    return layers.reshape(-1,8)

  def boundary(
      self,
      label: Literal["top", "bottom"],
      *,
      masked: bool = False
  ) -> ebt.NDElements:
    label = str(label)
    blocks = self.connectivity()
    if masked:
      mask = self.get_mask()
      mask2D = np.repeat(mask, 8).reshape((-1,8))
      hex_layer = np.ma.array(blocks, mask=mask2D) # 0 -> excluded
    else:
      hex_layer = blocks

    # Handle top or bottom boundaries
    labell = label.lower()
    if labell in ("top", "bottom"):
      if labell == "top":
        bnd = hex_layer[...,indexers.TOP]
      else:
        bnd = hex_layer[...,indexers.BOTTOM]
      if masked:
        bnd = bnd.compressed().reshape(-1,4)
      return bnd

    # Extract side faces
    side_faces = hex_layer[...,indexers.SIDE_FACES]
    addr = self.bottom.quads.boundary_addresses(label)
    hex_idx = addr[:,0]
    side_idx = addr[:,1]
    faces = side_faces[hex_idx,side_idx]
    if masked:
      faces = faces.compressed().reshape(-1,4)
    return faces

  def project_boundary(
      self,
      label: str,
      name_1: str,
      name_2: str | None = None,
      *,
      nodes: bool = True,
      wires: bool = True,
      sides: bool = True
  ):
    self.top.project_boundary(label, name_1, name_2, nodes=nodes, wires=wires)
    self.bottom.project_boundary(label, name_1, name_2, nodes=nodes, wires=wires)
    if sides:
      blocks = self.connectivity()
      bnd_addr = self.bottom.quads.boundary_addresses(label)
      elem_ids, side_ids = bnd_addr[:,0], bnd_addr[:,1]
      side_faces = blocks[...,indexers.SIDE_FACES][elem_ids,side_ids]
      self.projections.add_quads(side_faces, name_1)
      if wires:
        side_wires = blocks[...,indexers.SIDE_EDGE_LOOP][elem_ids,side_ids]
        self.projections.add_wires(side_wires, name_1, name_2)

  def set_cell_zone(self, zone_name: str) -> Self:
    """
    Set the stack's cell zone. Used to set block cell zones on the final mesh.
    """
    self.cell_zone = str(zone_name)
    return self

  def mask_blocks(self, mask: ebt.NDIndices) -> Self:
    """
    Exclude blocks at the target indices for addition to the final mesh.
    """
    blocks = self.connectivity()
    ids = elem.curate(
      mask,
      min_index=blocks.min(),
      max_index=blocks.max(),
      label="mask indices"
    )
    self.masked_blocks.append(ids.flatten())
    return self

  def get_mask(self) -> NDArray[np.bool]:
    """
    Return the excluded block's mask, if any.
    """
    layer_mask = np.zeros(self.num_blocks, bool)
    if len(self.masked_blocks) > 0:
      mask_ids = np.unique(self.masked_blocks)
      layer_mask[mask_ids] = 1
    return layer_mask

  def add_cross_sections(
      self,
      cs_points: ArrayLike,
      edge_cls: type[edges.Edge]
  ) -> Self:
    """
    Add cross sectional data for smooth transitions between bottom and top face planes.
    """
    self.cross_sections = CrossSections(cs_points, self.bottom.quads, edge_cls)
    return self

  def yield_side_edges(self) -> Iterator[edges.Edge]:
    """
    Yield all available side edges.
    """
    yield from self.edge_map.instructions.values()
    if self.cross_sections is not None:
      node_ids = np.arange(self.bottom.quads.num_nodes)
      yield from self.cross_sections.as_side_edges(node_ids)

  def hex_to_wires(self) -> ebt.NDElements:
    """
    Get the blocks as a (N, 12, 2) wire element array.
    """
    blocks = self.connectivity()
    return blocks[..., indexers.EDGE_SET]

  def hex_to_faces(self) -> ebt.NDElements:
    """Get the blocks as a (N, 6, 4) quad element array."""
    blocks = self.connectivity()
    return blocks[..., indexers.HEX_FACES]

  def copy(
      self,
      *,
      keep_cell_zone: bool = True
  ) -> "FaceStack":
    cpy = deepcopy(self)
    if not keep_cell_zone:
      cpy.cell_zone = None
    return cpy

  @property
  def num_blocks(self) -> int:
    return self.bottom.quads.num_quads

  @property
  def parts(self) -> Iterator[edges.Edge | CrossSections]:
    geom_iter =  chain(self.bottom.parts, self.top.parts, self.edge_map.yield_all(), [self.cross_sections])
    for gm in geom_iter:
      if gm is not None:
        yield gm

  @property
  def points(self) -> NDArray:
    return np.vstack((self.bottom.points, self.top.points))

  @points.setter
  def points(self, points: ArrayLike):
    pts = geom.match_point_size(self.points, points, "FaceStack")
    n_bottom = self.bottom.num_points
    self.bottom.points = pts[:n_bottom]
    self.top.points = pts[n_bottom:].copy()

  def __repr__(self) -> str:
    bottom = self.bottom
    top = self.top
    label = self.label
    return f"{self.__class__.__qualname__}({bottom=}, {top=}, {label=})"


if __name__ == "__main__":
  pass
