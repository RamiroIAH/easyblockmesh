from collections.abc import Iterator, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

import easyblockmesh.core.geometry as geom
import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.foam import edges
from easyblockmesh.settings import config


def parametrize_edge_chain(  # noqa: ANN201
    points: ArrayLike,
    edge_list: list[edges.Edge],
    ds: float = 1e-3
):
  """
  Compute the parametrization of the edge chain defined by the point joints and edge
  elements.
  """
  pts = f.array_3d(points, config.dtype_float).reshape(-1,3)
  n_pts = len(pts)
  numel = n_pts - 1
  n_edges = len(edge_list)
  if numel != n_edges:
    msg = f"Cannot parametrize with {n_edges} edges and {n_pts} points. Please provide {n_pts - 1} edges (N - 1 points)"
    raise ValueError(msg)

  start_pts = pts[:-1]
  end_pts = pts[1:]

  # Compute arc lengths dynamically for each edge segment once
  lengths = np.array([
      float(edges.edge_arc_length(edge, start_pts[i], end_pts[i], ds)(1.0))
      for i, edge in enumerate(edge_list)
  ], dtype=config.dtype_float)

  total_length = np.sum(lengths)
  if total_length <= config.vsmall:
    lengths = np.ones(len(edge_list), dtype=config.dtype_float)
    total_length = float(len(edge_list))

  # Normalized cumulative boundaries: [0.0, l1/L, (l1+l2)/L, ..., 1.0]
  cum_lengths = np.concatenate(([0.0], np.cumsum(lengths) / total_length))

  # Pre-create parameterizers for each edge to avoid overhead during evaluation
  edge_evaluators = [
      edges.parametrize_edge(edge, start_pts[i], end_pts[i])
      for i, edge in enumerate(edge_list)
  ]

  def evaluate(t: ebt.Parameter) -> NDArray:
    t_arr, is_scalar = f.curate_parameter(t, backtrace=True)
    result = np.zeros((len(t_arr), 3), dtype=config.dtype_float)
    # Find which edge index each global t belongs to
    edge_indices = np.searchsorted(cum_lengths, t_arr, side="right") - 1
    edge_indices = np.clip(edge_indices, 0, len(edge_list) - 1)

    # Evaluate each edge natively for its assigned t values
    for idx, Pt in enumerate(edge_evaluators):
      mask = (edge_indices == idx)
      if not np.any(mask):
        continue

      t_sub = t_arr[mask]
      l_start = cum_lengths[idx]
      l_end = cum_lengths[idx+1]
      span = l_end - l_start

      # Map global t interval down to local [0, 1] for this specific edge
      if span > config.vsmall:
        t_local = (t_sub - l_start) / span
      else:
        t_local = np.zeros_like(t_sub)

      result[mask] = Pt(t_local).astype(result.dtype)

    return result[0] if is_scalar else result

  return evaluate


class CurveChain(geom.Composite):
  """
  A curve defined by points as joints and edges as elements.
  """
  def __init__(
      self,
      points: ArrayLike,
      elems: Sequence[edges.Edge|None]|None = None,
      name: str|None = None,
  ):
    pts = f.array_3d(points, config.dtype_float).reshape(-1,3)
    n_pts = len(pts)
    numel = n_pts - 1
    if elems is None:
      edge_elems = [edges.Line()] * numel
    else:
      edge_elems = tuple((e if isinstance(e, edges.Edge) else edges.Line()) for e in elems)

    n_elems = len(edge_elems)
    min_pts = 2
    if n_pts < min_pts:
      msg = f"Expected at least two points, got {n_pts}"
      raise ValueError(msg)

    if numel != n_elems:
      msg = f"Expected {numel} edge elements for {n_pts} points, got {n_elems}"
      raise ValueError(msg)

    super().__init__(pts)
    self.edges = edge_elems
    self.name = str(name) if name is not None else None
    self.ds: float = 1e-3

  def reverse(self):
    """
    Reverse the orientation (flow) of the curve chain.
    """
    self.points = self.points[::-1]
    rev: list[edges.Edge|edges.Line] = []
    for edge in reversed(self.edges):
      edge.points = edge.points[::-1]
      rev.append(edge)
    self.edges = tuple(rev)

  def parameters(self) -> NDArray:
    """
    Compute the curve's node (joint) parameters.
    """
    _, t = f.curve_param_map(self.points)
    return t

  def node_parametrization(self) -> ebt.ParametricSpace:
    """
    Compute a parametrization using the node parameters with linear interpolation.
    """
    return f.parametrize_curve(self.points)

  def full_parametrization(self): # noqa: ANN201
    """
    Compute a parametrization using all the points available on the curve chain (joints and edge points included).
    """
    return parametrize_edge_chain(self.points, self.edges, self.ds)

  def evaluate(self, t: ebt.Parameter) -> NDArray:
    """
    Evaluate the full parametrization of the curve chain.
    """
    return self.full_parametrization()(t)

  @property
  def num_edges(self) -> int:
    return len(self.edges)

  @property
  def parts(self) -> Iterator[edges.Edge]:
    yield from (x for x in self.edges if isinstance(x, edges.Edge))

  def __call__(self, t: ebt.Parameter) -> NDArray:
    return self.evaluate(t)

  def __repr__(self) -> str:
    return f"{self.__class__.__qualname__}(num_edges={self.num_edges})"


if __name__ == "__main__":
  pass
