"""
Topology Addressing and OpenFOAM Bridging Model
===============================================

This module defines the topological addressing convention used to map user-facing
element and corner identifiers to OpenFOAM's global hexahedral blockMesh
connectivity structures.

Core Addressing Paradigm
------------------------

All nodes, edges (wires), and faces (quads) within a block are addressed via tuples
containing an **element index** and a **corner index**: `(element_id, corner_id)`.

For a 3D hexahedral block (formed by bottom and top quadrilateral planes),
corners and edges are mapped systematically using a standard counter-clockwise
(or right-handed) local indexing stencil.

Local Quad Stencil & Corner Mapping
-----------------------------------

- Nodes: n0, n1, n2, n3 (Bottom Quad) / n4, n5, n6, n7 (Top Quad)
- Wires: w0, w1, w2, w3 (Perimeter edges)
- Corners:
  - 0 -> n0 (w0)
  - 1 -> n1 (w1)
  - 2 -> n2 (w2)
  - 3 -> n3 (w3)

Edge and Side Conventions
-------------------------

1. **In-Plane Edges (Bottom/Top Quads):**
   - Edge `w0` connects corner 0 -> 1
   - Edge `w1` connects corner 1 -> 2
   - Edge `w2` connects corner 2 -> 3
   - Edge `w3` connects corner 3 -> 0

2. **Vertical Pillar Edges (3D Hex Extrusions):**
   - Vertical edges connecting the bottom quad to the top quad share the
     **same corner ID** as their base node on the quad model.
   - For example, vertical edge starting at corner `0` corresponds to corner `0`
     (connecting bottom node `0` to top node `4`), edge at corner `1` corresponds
     to corner `1`, and so forth (mapping to OpenFOAM edges 8, 9, 10, 11).

3. **Faces (Sides):**
   - Face definitions follow local side indexing where `side_0` corresponds
     to the front face bounded by the span from `corner_0` to `corner_1`.
"""
from collections.abc import Iterable, Iterator
from copy import deepcopy
from dataclasses import KW_ONLY, dataclass, field
from typing import Literal, Self

import numpy as np

import easyblockmesh.core.elements as elem
import easyblockmesh.ebtyping.ebtypes as ebt
from easyblockmesh.util import indexers


@dataclass(slots=True)
class WireInstruction(ebt.SupportsCopy):
  """
  A wire instruction is defined by (element_id, corner_id) or (element_id, corner_id)
  using the standard quad model (see src.core.addressing for more info on the model).:
  """
  element_id : ebt.ElementIndex = -1
  corner_id  : ebt.CornerIndex = -1
  _: KW_ONLY
  keep       : bool = False
  propagate  : bool = True
  wire       : ebt.Wire = field(init=False, default=(-1, -1)) # Assigned dynamically

  def set_wire_address(
      self,
      element_id: ebt.ElementIndex,
      corner_id: ebt.CornerIndex,
  ) -> Self:
    """
    Define the wire address (element_id, corner_id) tuple for this instruction. Element
    and corner indices must be positive. The corner index must be one of (0,1,2,3).
    """
    self.element_id = int(element_id)
    self.corner_id = int(corner_id)
    return self

  def set_propagation(
      self,
      keep: bool = True,  # noqa: FBT001, FBT002
      propagate: bool = True  # noqa: FBT001, FBT002
  ) -> Self:
    """Define propagation metadata."""
    self.keep = bool(keep)
    self.propagate = bool(propagate)
    return self

  def set_wire(
      self,
      start: int,
      end: int
  ) -> Self:
    """
    Set this instruction's wire (start, end) tuple. Usually left as is and assigned during meshing.
    The wire indices must be positive.
    """
    self.wire = start, end
    return self

  def canonical_wire(self) -> ebt.Wire:
    """
    Get the wire (start, end) with start <= end.
    """
    s, e = self.wire
    return min(s,e), max(s,e)

  def wire_address(self) -> ebt.WireAddress:
    """
    Get the wire address (element_id, corner_id).
    """
    return self.element_id, self.corner_id

  def has_wire(self) -> Self:
    """
    Returns true if this instruction has a valid wire.
    """
    return all((
      self.wire[0] >= 0,
      self.wire[1] >= 0
    ))

  def inverse_wire(self) -> ebt.Wire:
    """
    Get the reversed wire (end, start).
    """
    return self.wire[1], self.wire[0]

  def is_collapsed(self) -> bool:
    """
    Returns true if start == end for this instruction's wire. If the wire is invalid, return False.
    """
    if not self.has_wire():
      return True
    return self.wire[0] == self.wire[1]

  def is_valid(self) -> bool:
    """
    Returns true if element and corner ids are positive and corner is one of (0,1,2,3).
    """
    return self.element_id >= 0 and self.corner_id in indexers.QUAD_CORNERS

  def edge_index(
      self,
      search_mode: Literal["bottom", "top", "sides"]
  ) -> int | None:
    """
    Return the instruction's edge index using a search mode.
    """
    if not self.is_valid():
      return None

    match search_mode.lower():
      case "bottom":
        edge_indices = (0, 5, 1, 4)
      case "top":
        edge_indices = (3, 6, 2, 7)
      case "sides":
        edge_indices = (8, 9, 10, 11)
      case _:
        msg = f"Unrecognized mode '{search_mode}'. Valid modes are 'bottom', 'top' or 'sides'"
        raise ValueError(msg)
    return edge_indices[self.corner_id]

  def __hash__(self) -> int:
    """Return hash(self.wire_address())"""
    return hash(self.wire_address())


class SupportsWireInstruction:
  """
  Contains an `instruction` attribute of `WireInstruction` type. Used as an interface or mixin class.
  """
  instruction: WireInstruction

  def set_instruction(
      self,
      element_id: ebt.ElementIndex = 0,
      corner_id: ebt.CornerIndex = 0,
      *,
      keep: bool = True,
      propagate: bool = True
  ) -> Self:
    """Set the wire instruction using a wire address and propagation metadata.

    Parameters
    ----------
    element_id : int, optional
        Positive element index, by default 0
    corner_id : ebt.CornerIndex, optional
        Positive corner or side index, by default 0
    keep : bool, optional
        Whether to keep this object during propagation thus avoiding overrides, by default True
    propagate : bool, optional
        Whether to propagate this object's data into adjacent elements, by default True

    Returns
    -------
      Self
    """
    self.instruction.set_wire_address(element_id, corner_id).set_propagation(keep, propagate)
    return self


def rename_dict_label(
    target_dict: dict,
    current_label: str,
    new_label: str
):
  """
  Change a dict's key with a new one.
  """
  value = target_dict.pop(current_label)
  target_dict[new_label] = value


@dataclass
class WireMap[T: SupportsWireInstruction](ebt.SupportsLabeling, ebt.SupportsCopy):
  """
  Define wire data along labeled paths.
  """
  paths        : dict[str, ebt.NDIndices] = field(default_factory=dict)
  instructions : dict[ebt.WireAddress, T] = field(default_factory=dict)
  uniform_ins  : dict[str, T] = field(default_factory=dict)
  path_aliases : dict[str, str] = field(default_factory=dict)

  def __post_init__(self):
    super().__init__()

  def has_paths(self) -> bool:
    """
    Returns true if this map has paths.
    """
    return len(self.paths) > 0

  def get_path(self, path: str) -> ebt.NDIndices:
    """
    Get the path using a path key or path alias.
    """
    user_path = str(path)
    key = self.path_aliases.get(user_path)
    alias_cue = ""
    if key is None:
      key = user_path
    else:
      alias_cue = f" from alias {user_path}"

    try:
      return self.paths[key]
    except KeyError as err:
      msg = f"Path '{key}'{alias_cue} not found. Available paths: {self.path_names}"
      raise KeyError(msg) from err

  def set_uniform(
      self,
      path: str,
      data: T
  ) -> Self:
    """
    Set the path's instruction data with a single object.
    """
    path = str(path)
    not_in_paths = (
      path not in self.paths,
      path not in self.path_aliases
    )
    if all(not_in_paths):
      msg = f"Path '{path}' not in paths or path aliases!"
      raise ValueError(msg)

    self.uniform_ins[path] = data
    return self

  def create_path(
      self,
      label: str,
      path: ebt.NDIndices
  ) -> Self:
    """
    Create a new path using a key (label) and a wire address array of shape (N, 2).
    """
    addr_arr = elem.asndelements(path).reshape(-1,2)
    self.paths[str(label)] = addr_arr
    return self

  def rename_path(self, current_label: str, new_label: str):
    """Rename a path using a new label."""
    rename_dict_label(self.paths, str(current_label), str(new_label))

  def define(
      self,
      data: T,
      element_id: ebt.ElementIndex,
      corner_id: ebt.CornerIndex,
      *,
      keep: bool = True,
      propagate: bool = True
  ) -> T:
    """
    Define data linked to a wire instruction defined by (element_id, corner_id).
    """
    ins = data.instruction.set_wire_address(element_id, corner_id).set_propagation(keep, propagate)
    if not ins.is_valid():
      msg = f"Cannot define {T.__class__.__qualname__} with an invalid instruction."
      raise ValueError(msg)

    self.instructions[data.instruction.wire_address()] = data
    return data

  def yield_path_instructions(self, path: str) -> Iterator[WireInstruction]:
    """
    Yield a path's wire instructions from its address array.
    """
    addr_arr = self.get_path(path)
    for addr in addr_arr:
      elem_id, corner = tuple(addr)
      yield WireInstruction(elem_id, corner)

  def define_path(
      self,
      path: str,
      data: Iterable[T]
  ) -> list[T]:
    """
    Define multiple data linked to wire instructions over a path.
    Ideally N elements should be passed for N wire addresses.
    """
    path_ins = self.yield_path_instructions(path)
    added = []
    for ins, dat in zip(path_ins, data, strict=False):
      added_elem = self.define(
        dat,
        ins.element_id,
        ins.corner_id,
        keep=ins.keep,
        propagate=ins.propagate
      )
      added.append(added_elem)
    return added

  def yield_uniform(self, path: str) -> Iterator[T]:
    """
    Yield the path's uniform assigned data, if any, with valid wire instructions.
    """
    uni = self.uniform_ins.get(path)
    if uni is None:
      return
    for ins in self.yield_path_instructions(path):
      if ins is None:
        continue
      if not ins.is_valid():
        continue
      c = deepcopy(uni)
      c.instruction = ins
      yield c

  def yield_all(self) -> Iterator[T]:
    """
    Yield data linked to all paths and individual instructions.
    """
    for path in self.uniform_ins:
      yield from self.yield_uniform(path)
    yield from self.instructions.values()

  def search(
      self,
      element_id: ebt.ElementIndex,
      corner_id: ebt.CornerIndex
  ) -> T | None:
    """
    Search the data linked to the wire instruction defined by (element_id, corner_id).
    """
    return self.instructions.get((element_id, corner_id))

  def remove(
      self,
      element_id: ebt.ElementIndex,
      corner_id: ebt.CornerIndex
  ) -> T | None:
    """
    Remove the data linked to the wire instruction defined by (element_id, corner_id).
    """
    return self.instructions.pop((element_id, corner_id), None)

  @property
  def path_names(self) -> tuple[str, ...]:
    all_names = tuple(self.paths.keys()) + tuple(self.path_aliases.keys())
    return tuple(set(all_names))

  def __repr__(self) -> str:
    paths = self.path_names
    num_defined = len(self.instructions)
    label = self.label
    return f"{self.__class__.__qualname__}({paths=}, {num_defined=}, {label=})"


def node_to_address(
    node_query: ebt.NDElements,
    quads: ebt.NDElements,
    *,
    return_all_occurrences: bool = False
) -> ebt.NDIndices|list[ebt.NDIndices]:
  """
  Query the quad elements as nodes and return the (N,2) wire address array.
  """
  nodes = np.atleast_1d(elem.asndelements(node_query))
  quad_elem = elem.check_category(quads, elem.QUAD).reshape(-1,4)
  unique_nodes = np.unique(nodes)
  if not return_all_occurrences:
    # Label quad ids
    M = len(quad_elem)
    quad_nodes = quad_elem.ravel()
    quad_ids = np.repeat(np.arange(M), repeats=4)
    quad_corners = np.tile(np.asarray((0,1,2,3)), reps=M).flatten()
    unique_quad_nodes, unique_index = np.unique(quad_nodes, return_index=True)
    unique_ids = quad_ids[unique_index]
    unique_corners = quad_corners[unique_index]
    search_ids = np.searchsorted(unique_quad_nodes, unique_nodes)
    return np.column_stack((unique_ids[search_ids], unique_corners[search_ids])).reshape(-1,2)

  # Map ALL occurrences (handles shared nodes across elements)
  queries = []
  for node in unique_nodes:
    query = np.argwhere(node == quad_elem)
    if query.size == 0:
      continue
    queries.append(query.reshape(-1,2))
  return queries


def address_to_node(
    address_array: ebt.NDIndices,
    quads: ebt.NDElements
) -> ebt.NDElements:
  """
  Returns quad nodes from an (N, 2) wire address array.
  """
  ar = elem.asndelements(address_array).reshape(-1,2)
  quad_elem = elem.check_category(quads, elem.QUAD).reshape(-1,4)
  num_quads = len(quad_elem)
  q_ids = np.clip(ar[:,0], 0, num_quads)
  c_ids = np.clip(ar[:,1], 0, 3)
  return quad_elem[q_ids,c_ids].flatten()


def wire_to_address(
    wire_query: ebt.NDElements,
    quads: ebt.NDElements,
    *,
    return_all_occurrences: bool = False
) -> ebt.NDIndices|list[ebt.NDIndices]:
  """
  Query the quad elements as wires and return the (N,2) wire address array.
  """
  wire_elem = elem.check_category(wire_query, elem.WIRE).reshape(-1,2)
  quad_elem = elem.check_category(quads, elem.QUAD).reshape(-1,4)
  wire_queries = np.sort(wire_elem)
  wire_db = np.sort(quad_elem[...,indexers.QUAD_LOOP])
  if not return_all_occurrences:
    return elem.find_elements(wire_queries, wire_db, sort_queries=False, sort_db=False).reshape(-1,2)

  matches = []
  for query in wire_queries:
    match_mask = np.all(wire_db == query, axis=-1)
    found_pairs = np.argwhere(match_mask).reshape(-1,2)
    matches.append(found_pairs)
  return matches


def address_to_wire(
    address_array: ebt.NDIndices,
    quads: ebt.NDElements
) -> ebt.NDElements:
  """
  Returns wire elements from an (N, 2) wire address array.
  """
  ar = elem.asndelements(address_array).reshape(-1,2)
  quad_elem = elem.check_category(quads, elem.QUAD).reshape(-1,4)
  num_quads = len(quad_elem)
  q_ids = np.clip(ar[:,0], 0, num_quads)
  c_ids = np.clip(ar[:,1], 0, 3)
  wires = quad_elem[...,indexers.QUAD_LOOP]
  return wires[q_ids,c_ids].reshape(-1,2)


@dataclass
class QuadMap(ebt.SupportsLabeling, ebt.SupportsCopy):
  """
  Defines quad connectivity and boundary.
  """
  quad_connect : ebt.NDElements
  boundary     : ebt.LabeledElements = field(default_factory=dict)

  def __post_init__(self):
    self.quad_connect = elem.check_category(self.quad_connect, elem.QUAD).reshape(-1,4)
    self.boundary = self.boundary or {"default_boundary":elem.quad_boundary(self.quad_connect)}
    super().__init__()

  def rename_boundary(self, current_label: str, new_label: str):
    """
    Rename a set of boundary elements with a new key (label).
    """
    rename_dict_label(self.boundary, str(current_label), str(new_label))

  def node_addresses(self) -> ebt.NDIndices:
    """
    Returns the (N, 2) wire address array for every node quad connectivity.
    """
    return node_to_address(np.arange(self.num_nodes), self.quad_connect)

  def boundary_addresses(self, label: str) -> ebt.NDIndices:
    """
    Returns the (N, 2) wire address array for every wire in the target boundary element set.
    """
    return wire_to_address(self.boundary[str(label)], self.quad_connect)

  def quad_to_wires(self) -> ebt.NDElements:
    """Get the plane's quads as a (N, 4, 2) wire element array."""
    return self.quad_connect[..., indexers.QUAD_LOOP]

  @property
  def boundary_labels(self) -> tuple[str, ...]:
    return tuple(self.boundary.keys())

  @property
  def num_quads(self) -> int:
    return len(self.quad_connect)

  @property
  def num_nodes(self) -> int:
    return np.max(np.unique(self.quad_connect)) + 1

  def __repr__(self) -> str:
    num_quads = self.num_quads
    boundary = self.boundary_labels
    label = self.label
    return f"{self.__class__.__qualname__}({num_quads=}, {boundary=} {label=})"


if __name__ == "__main__":
  pass
