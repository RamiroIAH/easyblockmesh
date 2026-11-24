"""
Generate lookup data for tracking neighbors/elements across connectivity arrays.
"""
from typing import Any, TypedDict

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.spatial import KDTree

from easyblockmesh.settings import config
from easyblockmesh.util.mathfuncs import quantize


def tokenize(
    data: ArrayLike,
    dtypef: DTypeLike | None = None,
    dtypei: DTypeLike | None = None,
    tol: float | None = None
) -> NDArray:
  """
  Tokenize the data into a 1D void data view.
  """
  fdtype = dtypef if dtypef is not None else config.dtype_float
  idtype = dtypei if dtypei is not None else config.dtype_int
  tol = float(tol) if tol is not None else config.merge_tol
  # Quantize the coordinate space
  qv = quantize(data, fdtype, idtype, tol)
  # Flatten into 1D void tokens for rapid evaluation
  void_dtype = np.dtype((np.void, qv.dtype.itemsize * qv.shape[-1]))
  view_1d = np.ascontiguousarray(qv).view(void_dtype).ravel()
  return view_1d


def quantized_lookup(
    query: ArrayLike,
    db: ArrayLike,
    tol: float|None=None
) -> NDArray[np.integer]:
  """
  Database label lookup based on vector quantization. Returns the found index of
  each query on the db. If not found, a -1 flag is added.
  """
  vec = np.asarray(db)
  view_1d = tokenize(vec, tol=tol)

  unique_tokens, unique_map = np.unique(
    view_1d,
    return_index=True,
    axis=0
  )

  query_vector = np.asarray(query)
  query_tokens = tokenize(query_vector, tol=tol)

  # Binary search against the unique key library
  indices = np.searchsorted(unique_tokens, query_tokens)
  indices = np.clip(indices, 0, len(unique_tokens) - 1)

  # Mask check for absolute membership confirmation
  mask = unique_tokens[indices] == query_tokens

  # Instead of returning the raw key ID (0, 1, 2...),
  # map it back to the first original row index using our tracking array
  first_row_indices = unique_map[indices]
  final_indices = np.where(mask, first_row_indices, -1)
  return final_indices


class KDTreeArgs(TypedDict, total=False):
  data: ArrayLike
  leafsize: int
  compact_nodes: bool
  copy_data: bool
  balanced_tree: bool
  boxsize: Any | None

class BallPointArgs(TypedDict, total=False):
  tol: float|None
  p: float
  eps: float
  workers: int
  return_sorted: Any | None
  return_length: bool

def kdtree_lookup(
    query: ArrayLike,
    db: ArrayLike,
    tol: float | None = None,
    kdtree_args: KDTreeArgs | None = None,
    ball_point_args: BallPointArgs | None = None
) -> tuple[NDArray[np.integer], KDTree]:
  """
  Create a database label lookup index using `scipy.spatial.KDTree`.
  The lookup is performed by using `query_ball_point()`. If a query is not found,
  a -1 flag is added.
  """
  kdtree_args = kdtree_args or KDTreeArgs()
  ball_point_args = ball_point_args or BallPointArgs()
  ball_point_args.pop("r", None)

  data = kdtree_args.pop("data", db)
  tree = KDTree(data, **kdtree_args)

  q_vector = np.asarray(ball_point_args.pop("x", query))
  tol = float(tol) if tol is not None else config.merge_tol
  all_neighbors = tree.query_ball_point(x=q_vector, r=tol, **ball_point_args)

  final_idx = np.arange(len(q_vector), dtype=config.dtype_int)
  visited_ids = set()
  for i, neighbors in enumerate(all_neighbors):
    if i in visited_ids:
       continue
    if not neighbors:
      final_idx[i] = -1
      continue
    final_idx[neighbors] = min(neighbors)
    visited_ids.update(neighbors)
  return final_idx, tree


if __name__ == "__main__":
  pass


