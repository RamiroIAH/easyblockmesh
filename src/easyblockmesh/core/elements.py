"""
Create, query and manipulate element connectivity arrays.
"""
from collections.abc import Sequence
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.ebtyping.exceptions as ebe
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.settings import config
from easyblockmesh.util import indexers


# Elements
class ElementType(IntEnum):
  """Int enum for element types."""
  # Number of indices along last axis
  EMPTY = 0
  NODE = 1
  WIRE  = 2
  QUAD  = 4
  HEX   = 8

EMPTY = ElementType.EMPTY
NODE = ElementType.NODE
WIRE = ElementType.WIRE
QUAD = ElementType.QUAD
HEX = ElementType.HEX

SIZE_TO_ELEMENT_TYPE = {
  0: EMPTY,
  1: NODE,
  2: WIRE,
  4: QUAD,
  8: HEX
}

CATS = (
  EMPTY,
  NODE,
  WIRE,
  QUAD,
  HEX
)

def asndelements(
    elements: ArrayLike,
    dtype: DTypeLike | None = None
) -> ebt.NDElements:
  """
  Checks that elements are positive, else raise a `UnboundElementError`.
  """
  arr = np.asarray(elements, dtype)
  positive_indices = np.all(arr >= 0)
  if not np.isdtype(arr.dtype, "integral"):
    msg = f"Cannot create elements using non-integral dtypes (got {arr.dtype})"
    raise ValueError(msg)
  if not positive_indices:
    raise ebe.UnboundElementError("Elements contain negative indices!")
  return arr


def categorize_elements(elements: ebt.NDElements) -> ElementType:
  """
  Get the element category (EMPTY, NODE, WIRE, ...).
  If a category cannot be inferred, raise an `ElementCategorizationError`.
  """
  nde = asndelements(elements)
  if nde.size == 0:
    return EMPTY

  # Flat elements are treated as NODE elements
  if nde.ndim == 1:
    return NODE

  last_axis_size = nde.shape[-1]
  if last_axis_size not in ElementType:
    msg = f"Cannot categorize array with last axis size of {last_axis_size}. Valid sizes include: (0, 1, 2, 4, 8)"
    raise ebe.ElementCategorizationError(msg)
  return SIZE_TO_ELEMENT_TYPE[last_axis_size]


def check_category(
    elements: ebt.NDElements,
    *with_types: ElementType,
    include: bool = True
) -> ebt.NDElements:
  """
  Check the category of the target elements by inclusion or exclusion. If elements
  cannot be categorized with provided element types, raise an `ElementTypeError`.
  """
  nde = asndelements(elements)
  if len(with_types) == 0:
    raise ValueError("Cannot categorize elements with an empty category tuple.")
  valid_types = with_types if include else filter(lambda t: t not in with_types, ElementType)
  element_cat = categorize_elements(nde)
  cond = (element_cat == t for t in valid_types)
  if not any(cond):
    msg = f"Expected element of type(s) {tuple(x.name for x in with_types)}, got {element_cat.name}"
    raise ebe.ElementTypeError(msg)
  return nde


def check_bounds(
    elements: ebt.NDElements,
    max_index: int = -1,
    min_index: int = 0,
    label: str | None = None,
) -> ebt.NDElements:
  """
  Check the bounds of the target elements in [`min_index`, `max_index`]. If `max_index` == -1, the
  index is set to the maximum of the elements. Raises an `UnboundElementError`.
  """
  nde = asndelements(elements)
  max_, min_ = np.max(nde), np.min(nde)
  if max_index < 0:
    max_index = max_
  mini, maxi = min(min_index, 0), max(max_index, 0)
  if mini == maxi:
    raise ValueError(
      "Detected equal min and max thresholds:\n",
      f"User min: {min_index}. Curated min: {mini}\n"
      f"User max: {max_index}. Curated max: {maxi}"
    )
  if max_ > maxi or min_ < mini:
    msg = f"Elements are out of range [{mini}, {maxi}]" + f" ({label})" if label else ""
    raise ebe.UnboundElementError(msg)

  return nde

def curate(
    elements: ebt.NDElements,
    *with_types: ElementType,
    include: bool=True,
    min_index: int=0,
    max_index: int=-1,
    label: str
) -> ebt.NDElements:
  """
  For the target elements check the category and bounds. If any check is failed,
  raise an error.
  """
  nde = asndelements(elements)
  check_category(nde, *with_types, include)
  check_bounds(nde, max_index, min_index, label)
  return nde


def find_elements(
    queries: ebt.NDElements,
    db: ebt.NDElements,
    *,
    sort_queries: bool = True,
    sort_db: bool = True,
    return_mask: bool = False,
    return_unmatched: bool = False
) -> ebt.NDIndices|tuple[ebt.NDIndices, NDArray[np.bool], NDArray[np.intp]]:
  """
  Finds elements in 'db' matching any of the targets in 'queries'.

  Parameters:
    queries: array-like of shape (N, D) or (D,)
    db: array-like of shape (..., M, D)
    sort_queries: whether to sort the queries along the last axis
    sort_db: whether to sort db along the last axis
    return_mask: whether to return the mask used for extracting the matches
    return_unmatched: whether to return the indices of unmatched queries

  Returns:
    db indices of matched queries, mask, indices of unmatched queries
  """

  nde_queries = asndelements(queries)
  nde_db = asndelements(db)

  if sort_queries:
    nde_queries = np.sort(nde_queries, axis=-1)
  if sort_db:
    nde_db = np.sort(nde_db, axis=-1)

  # Expand dimensions for broadcasting:
  # queries -> shape (N, 1, 1, ..., 1, D)
  # db      -> shape (1, ..., M, D)
  # This aligns the NODE dimension D at the very end
  q_expanded = nde_queries.reshape(nde_queries.shape[0], *([1] * (nde_db.ndim - 1)), nde_queries.shape[-1])

  # Compare along the last dimension (D) to find exact NODE matches
  # Shape becomes (N, ..., M)
  matches_per_query = np.all(q_expanded == nde_db, axis=-1)

  # Collapse across queries (N) using logical OR (any query matched)
  # Shape becomes (..., M)
  mask = np.any(matches_per_query, axis=0)
  match_ids = np.argwhere(mask)

  if return_unmatched:
    db_axes = tuple(range(1, matches_per_query.ndim))
    found_query_mask = np.any(matches_per_query, axis=db_axes)  # Shape: (N,)
    unmatched_query_ids = np.argwhere(~found_query_mask).ravel() # 1D indices of missing queries

    if return_mask:
      return match_ids, mask, unmatched_query_ids
    return match_ids, unmatched_query_ids

  if not return_mask:
    return match_ids
  return match_ids, mask


def quad_boundary(quads: ebt.NDElements) -> ebt.NDElements:
  """
  Finds the boundary edges of a 2D quad element mesh.

  Parameters
  ----------
  elements : ebt.NDElements
      NDArray of shape (N, 4) containing node indices for N quads.

  Returns
  -------
  ebt.NDElements
      NDArray of shape (B, 2) containing unique boundary edges
      with preserved original node ordering (orientation).
  """
  elements = check_category(quads, QUAD)

  # Extract the 4 directed edges for all N quad elements:
  # (node0 -> node1), (node1 -> node2), (node2 -> node3), (node3 -> node0)
  edges = np.stack([
      elements[:, [0, 1]],
      elements[:, [1, 2]],
      elements[:, [2, 3]],
      elements[:, [3, 0]]
  ], axis=1).reshape(-1, 2)  # Shape: (4 * N, 2)

  # Sort node indices per edge ONLY for uniqueness matching (so [1, 2] == [2, 1])
  sorted_edges = np.sort(edges, axis=1)

  # Find unique edges and their frequency counts
  _, inverse_indices, counts = np.unique(
      sorted_edges, axis=0, return_inverse=True, return_counts=True
  )

  # Filter for edges that appear exactly ONCE across the entire mesh
  boundary_mask = (counts[inverse_indices] == 1)

  # Extract original edges to preserve element winding order / edge direction
  boundary_edges = edges[boundary_mask]

  return boundary_edges


def reorient_wires(
    wires: ebt.NDElements,
    quads: ebt.NDElements
) -> ebt.NDElements:
  """
  Reorient wire elements such that it follows the orientation of the quads.
  """
  quadelem = check_category(quads, QUAD)
  wirelem = check_category(wires, WIRE)

  # Convert quads into line element loops
  q2l = quadelem[...,indexers.QUAD_LOOP] # v0 -> v1, v1 -> v2, v2 -> v3, v3 -> v1
  query = find_elements(wirelem, q2l)
  if query.size == 0:
    raise ValueError("The line elements are not present in the quad elements")

  found_wires = q2l[query[:,0], query[:,1]] # Extract matches
  is_aligned = wirelem[:,0] == found_wires[:,0] # If first value matches, second must

  # Swap order where is not aligned
  return np.where(is_aligned, found_wires, found_wires[...,::-1])


def assemble_hex_layers(
    quad_elements: Sequence[ebt.NDElements]
) -> ebt.NDElements:
  """
  Assembles a sequence of 2D surface quad meshes into 3D hexahedral block
  connectivity array of shape (M, N, 8) layer by layer using cumulative vertex offsets.
  """
  # Unpack and validate quads elements
  quads_seq = [check_category(quads, QUAD) for quads in quad_elements]
  total_layers = len(quads_seq)

  min_layers = 2
  if total_layers < min_layers:
    raise ValueError("At least 2 quad layer arrays are required to assemble hex elements.")

  # Pre-compute vertex offsets for each layer plane based on unique node count per layer
  layer_node_counts = [np.max(q) + 1 for q in quads_seq]

  # Cumulative node offset array: [0, N_nodes_layer0, N_nodes_layer0 + N_nodes_layer1, ...]
  node_offsets = np.cumsum([0, *layer_node_counts[:-1]])

  hex_layers = []
  # Stack adjacent quad layers into hex blocks
  for k in range(total_layers - 1):
    bottom_shift = node_offsets[k]
    top_shift = node_offsets[k + 1]

    bottom_quads = quads_seq[k] + bottom_shift      # Nodes 0, 1, 2, 3
    top_quads = quads_seq[k + 1] + top_shift        # Nodes 4, 5, 6, 7

    # Horizontal stack along axis 1 to form (N, 8) hex blocks for layer k
    hex_block_layer = np.hstack([bottom_quads, top_quads])
    hex_layers.append(hex_block_layer)

  return np.array(hex_layers)


def sort_elements(elements: ebt.NDElements, coors: NDArray) -> ebt.NDElements:
  """
  Sort elements using the shoelace algorithm.
  """
  nde = asndelements(elements)
  if len(nde) <= 1:
    return nde

  pts = f.array_3d(coors).reshape(-1,3)
  if categorize_elements(nde) == NODE:
    pts = pts[np.newaxis,:,:]

  # Nodes from coordinates
  nodes = pts[nde]

  # Get centroid of each element
  centroids = np.mean(nodes, axis=1, keepdims=True).reshape((-1,3))

  # Centroid considering all nodes
  c0 = f.centroid(pts)

  # Produce triangles for normal calculation
  c0t = np.tile(c0, (nodes.shape[0], 1, 1))
  tri = np.concatenate((c0t, nodes), axis=1)
  normal = np.mean(f.avgnormal_batched(tri), axis=0).reshape(3)

  # Sort indices
  si = f.shoelace_argsort(centroids, normal, c0)
  return nde[si]


def unique_elements(
  elements: ebt.NDElements,
  *,
  return_index: bool = False,
  return_sorted: bool = False
) -> ebt.NDElements|tuple[ebt.NDElements, ebt.NDIndices]:
  """
  For a element array of size N, return the unique elements along the first axis.
  """
  elem_db = asndelements(elements)
  # Sort vertices along each row to get unique topological keys along N
  sorted_db = np.sort(elem_db)
  # Find unique rows and their indices
  _, indices = np.unique(sorted_db, axis=0, return_index=True)
  # Return original faces preserving original winding orientation
  unique_elems = sorted_db[indices] if return_sorted else elem_db[indices]
  if return_index:
    return unique_elems, indices
  return unique_elems


def cartesian_quad_connectivity(
    numeli: int,
    numelj: int
) -> NDArray:
  """
  Generates a vectorized (N, 4) counter-clockwise connectivity matrix
  for a structured 2D grid layout generated via meshgrid(indexing='ij').
  Quads are produced via row major formulation of nodes:

    n0: i * nj + j
    n1: (i + 1) * nj + j
    n2: (i + 1) * nj + (j + 1)
    n3: i * nj + (j + 1)

  The (N,4) array's quads are stored in a column major fashion.
  """
  numeli = max(int(numeli), 1)
  numelj = max(int(numelj), 1)
  if numeli * numelj == 0:
    return np.array([], dtype=config.dtype_int) # Empty elements

  nj = numelj + 1

  # Create an (ni-1, nj-1) tracking mesh grid of coordinate origins
  # This represents the bottom-left node (Node 0) of every single quad cell
  i, j = np.meshgrid(
    np.arange(numeli, dtype=config.dtype_int),
    np.arange(numelj, dtype=config.dtype_int),
    indexing="ij"
  )

  # Compute the flat linear buffer positions for Node 0
  node0 = i * nj + j

  # Derive the offset positions for the remaining vertices
  # tracking counter-clockwise configuration loops
  node1 = (i + 1) * nj + j
  node2 = (i + 1) * nj + (j + 1)
  node3 = i * nj + (j + 1)

  # Flatten columns and stack them into a standard cell-node connectivity table
  quads = np.column_stack((
      node0.ravel(),
      node1.ravel(),
      node2.ravel(),
      node3.ravel()
  ))

  return quads


CART_GRID_FRONT = (slice(0, 1), slice(None))   # i = 0 (bottom row)
CART_GRID_BACK  = (slice(-1, None), slice(None)) # i = -1 (top row)
CART_GRID_LEFT  = (slice(None), slice(0, 1))   # j = 0 (left col)
CART_GRID_RIGHT = (slice(None), slice(-1, None)) # j = -1 (right col)

def cartesian_index_grid(
    numeli: int,
    numelj: int
) -> ebt.NDElements:
  """
  Cartesian quads index grid.
  """
  numeli = max(int(numeli), 1)
  numelj = max(int(numelj), 1)
  element_grid = np.arange(numeli * numelj, dtype=config.dtype_int).reshape((numelj, numeli), order="F")
  return element_grid


def cartesian_boundary_addresses(
    numeli: int,
    numelj: int
) -> dict[str, ebt.NDIndices]:
  """
  Return cartesian quad boundary wire addresses
  """
  quads_idx = cartesian_index_grid(numeli, numelj)
  front_ids = quads_idx[CART_GRID_FRONT].flatten()
  back_ids = quads_idx[CART_GRID_BACK].flatten()
  left_ids = quads_idx[CART_GRID_LEFT].flatten()
  right_ids = quads_idx[CART_GRID_RIGHT].flatten()
  # Stack element id and corner
  front_addr = np.column_stack((front_ids, np.full_like(front_ids, 0)))
  back_addr = np.column_stack((back_ids, np.full_like(back_ids, 2)))
  left_addr = np.column_stack((left_ids, np.full_like(left_ids, 3)))
  right_addr = np.column_stack((right_ids, np.full_like(right_ids, 1)))

  return {
    "front": front_addr,
    "back": back_addr,
    "left": left_addr,
    "right": right_addr
  }


def cartesian_elements(
    numeli: int,
    numelj: int
) -> dict[str, ebt.NDElements]:
  """
  Create a element map for cartesian quads, front, back, left and right elements, indexed by ij.
  """
  quads = cartesian_quad_connectivity(numeli, numelj)
  index_grid = cartesian_index_grid(numeli, numelj)

  front = quads[index_grid[CART_GRID_FRONT].flatten(),...][:,[0,1]]
  back = quads[index_grid[CART_GRID_BACK].flatten(),...][:,[3,2]]
  left = quads[index_grid[CART_GRID_LEFT].flatten(),...][:,[0,3]]
  right = quads[index_grid[CART_GRID_RIGHT].flatten(),...][:,[1,2]]

  return {
    "quads"   : quads,
    "front"   : front,
    "back"    : back,
    "left"    : left,
    "right"   : right
  }


def cartesian_uv_coors(
    cartesian_elements: ebt.NDElements,
    nu: int,
    nv: int
) -> NDArray:
  """
  Maps cartesian elements with grid nodes (nu, nv)
  to computational domain coordinates (u, v) in [0, 1].
  """
  elem_ids = check_category(cartesian_elements, NODE, QUAD, WIRE)
  # Unravel global node IDs into column-major 2D grid indices (i, j)
  i_indices, j_indices = np.unravel_index(elem_ids, (nu, nv))

  # Map grid indices to [0, 1] computational space safely avoiding division by zero
  u = (i_indices / (nu - 1)).astype(config.dtype_float) if nu > 1 else np.zeros_like(i_indices, dtype=config.dtype_float)
  v = (j_indices / (nv - 1)).astype(config.dtype_float) if nv > 1 else np.zeros_like(j_indices, dtype=config.dtype_float)

  # Stack into shape (N, 4, 2) pairing each node with its (u, v) coordinates
  return np.stack((u, v), axis=-1)


if __name__ == "__main__":
  pass
