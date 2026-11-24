"""
Unifrom grid structures, usually created from transfinite interpolation.
"""
from itertools import chain
from typing import TypedDict, Unpack

import numpy as np
from numpy.typing import ArrayLike, NDArray

import easyblockmesh.core.elements as elem
import easyblockmesh.core.geometry as geom
import easyblockmesh.create.curve.curvechain as curve
import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.core import addressing
from easyblockmesh.create.createutil import validate_length, validate_radiuses
from easyblockmesh.create.faceplane import FacePlane, face_plane_factory
from easyblockmesh.foam import edges
from easyblockmesh.settings import config


def uniform_cartesian_quad_map(numel_u: int, numel_v: int) -> addressing.QuadMap:
  """
  Uniform cartesian grid quad map.
  """
  all_elements = elem.cartesian_elements(numel_u, numel_v)
  quads = all_elements.pop("quads")
  return addressing.QuadMap(quads, all_elements)


def uniform_cartesian_wire_paths(numel_u: int, numel_v: int) -> ebt.LabeledIndices:
  """
  Uniform cartesian grid wire paths.
  """
  return elem.cartesian_boundary_addresses(numel_u, numel_v)


class TfiGridArgs(TypedDict, total=False):
  rho_u: int | ebt.Parameter
  rho_v: int | ebt.Parameter
  u_edge_type: type[edges.Edge]
  v_edge_type: type[edges.Edge]
  tfi_surf_args: f.TfiSurfaceArgs

  @classmethod
  def defaults(cls) -> "TfiGridArgs":
    return TfiGridArgs(
      rho_u=0,
      rho_v=0,
      u_edge_type=edges.Spline,
      v_edge_type=edges.Spline,
      tfi_surf_args=f.TfiSurfaceArgs.defaults()
    )


class TransfiniteGrid(geom.SupportsGeometryGeneration):
  """
  Grid defined by four boundary curves.
  """
  def __init__(
      self,
      c_front: ebt.ParametricSpace,
      c_back: ebt.ParametricSpace,
      c_left: ebt.ParametricSpace,
      c_right: ebt.ParametricSpace,
  ):
    self.front = c_front
    self.back = c_back
    self.left = c_left
    self.right = c_right

  def create(  # noqa: PLR0915
      self,
      u: ebt.Parameter,
      v: ebt.Parameter,
      **tfi_grid_args: Unpack[TfiGridArgs]
  ) -> FacePlane:
    """
    Generate the grid with optional edge point density between nodal parameters.
    """
    tfi_args = TfiGridArgs.defaults()
    tfi_args.update(tfi_grid_args)

    U = f.check_collapsed_parameter(u)
    V = f.check_collapsed_parameter(v)
    Nu = len(U)
    Nv = len(V)

    min_points_per_axis = 2
    if Nu < min_points_per_axis:
      msg = f"Expected at least two points along U (got {Nu})"
      raise ValueError(msg)

    if Nv < min_points_per_axis:
      msg = f"Expected at least two points along V (got {Nv})"
      raise ValueError(msg)

    numel_u = Nu - 1
    numel_v = Nv - 1

    # Parametric suraface function
    front, back, left, right = (
      self.front,
      self.back,
      self.left,
      self.right
    )

    surf_args = tfi_args["tfi_surf_args"]
    St = f.transfinite_surf(front, back, left, right, **surf_args)
    pts = St(U, V).astype(config.dtype_float).reshape(-1,3)

    fp = face_plane_factory(
      point_factory=lambda: pts,
      quad_map_factory=lambda: uniform_cartesian_quad_map(numel_u, numel_v),
      edge_paths=lambda: uniform_cartesian_wire_paths(numel_u, numel_v),
      grading_paths=lambda: uniform_cartesian_wire_paths(numel_u, numel_v),
      label="transfinite_grid"
    )

    # Densified edges parameters
    rho_u = tfi_args["rho_u"]
    rho_v = tfi_args["rho_v"]
    u_edge_type = tfi_args["u_edge_type"]
    v_edge_type = tfi_args["v_edge_type"]

    u_edges = True
    v_edges = True
    if np.all(rho_u == 0):
      u_edges = False

    if np.all(rho_v == 0):
      v_edges = False

    if (not u_edges) and (not v_edges):
      return fp

    # Add plane edges
    rhoU = f.check_collapsed_parameter(rho_u)
    rhoV = f.check_collapsed_parameter(rho_v)

    quad_wires = np.sort(fp.quads.quad_to_wires()) # Get all quad wires and extract unique instances aligned with u, v
    M = len(quad_wires) # M quads
    quad_corners = np.tile(np.asarray((0, 1, 2, 3)), M) # Create an array to map quad corners to wires (M,4,2)
    quad_ids = np.repeat(np.arange(M), 4) # Create an array to map quad ids to wires (M,4,2)

    # Extract unique index to get unique wires, corners and quad ids
    _, unique_ids = np.unique(quad_wires.reshape(-1,2), return_index=True, axis=0)

    # Get the uv coors for all wires
    uv_coors = elem.cartesian_uv_coors(quad_wires, Nu, Nv)
    for i in unique_ids:
      quad_id = quad_ids[i]
      corner = quad_corners[i]
      is_u_wire = corner in {0, 2}
      uv_start, uv_end = uv_coors[quad_id, corner]
      edge_cls = u_edge_type if is_u_wire else v_edge_type
      RHO = rhoU if is_u_wire else rhoV

      # Select edge cls and parameters
      if is_u_wire and u_edges:
        # u varies, v is constant
        u_vals = f.densify_parameter(uv_start[0], uv_end[0], RHO)[1:-1]
        v_vals = np.full_like(u_vals, uv_start[1])

      if (not is_u_wire) and v_edges:
        # v varies, u is constant
        v_vals = f.densify_parameter(uv_start[1], uv_end[1], RHO)[1:-1]
        u_vals = np.full_like(v_vals, uv_start[0])

      else:
        continue

      edge_pts = St(u_vals, v_vals).astype(config.dtype_float).reshape(-1,3)
      edge = edge_cls(edge_pts)
      fp.define_edge(edge, quad_id, corner)

    fp.set_label("transfinite_grid")
    fp.edge_map.set_label("transfinite_grid")
    fp.grading_map.set_label("transfinite_grid")
    return fp


def sort_bounding_corners(
    corner_1: ArrayLike,
    corner_2: ArrayLike
) -> tuple[NDArray, NDArray]:
  """
  Validates and sorts two opposite corners. Allows flat planar grids
  (one zero-span axis) while rejecting degenerate lines or points
  (two or more zero-span axes).
  """
  c1 = f.array_3d(corner_1, config.dtype_float)
  c2 = f.array_3d(corner_2, config.dtype_float)

  lower_left = np.minimum(c1, c2)
  upper_right = np.maximum(c1, c2)

  spans = upper_right - lower_left
  zero_span_count = np.sum(spans <= config.merge_tol)

  count_trigger = 2
  if zero_span_count >= count_trigger:
    msg = (
      f"Invalid corners ({c1}, {c2}). Spans are {spans}. "
      "At least two axes have a span smaller than merge_tol, indicating the points collapse onto a line or point."
    )
    raise ValueError(msg)

  return lower_left, upper_right


class CartesianGrid(TransfiniteGrid):
  """
  Uniform cartesian grid.
  """
  def __init__(
      self,
      corner_1: ArrayLike,
      corner_2: ArrayLike
  ):
    ll, ur = sort_bounding_corners(corner_1, corner_2)
    lower_left = ll
    upper_right = ur

    # 3D extrema from sorted bounds
    xmin, ymin, zmin = lower_left.reshape(3)
    xmax, ymax, zmax = upper_right.reshape(3)

    # Construct the 4 corner points in 3D space
    # (Assuming an axis-aligned rectangular patch face)
    p00 = np.array([xmin, ymin, zmin], dtype=config.dtype_float)
    p10 = np.array([xmax, ymin, zmin], dtype=config.dtype_float)
    p01 = np.array([xmin, ymax, zmax], dtype=config.dtype_float)
    p11 = np.array([xmax, ymax, zmax], dtype=config.dtype_float)

    # Define the 4 boundary line functions with full 3D endpoints
    front = f.lerp(p00, p10)  # 00 -> 10
    back  = f.lerp(p01, p11)  # 01 -> 11
    left  = f.lerp(p00, p01)  # 00 -> 01
    right = f.lerp(p10, p11)  # 10 -> 11

    super().__init__(
      front,
      back,
      left,
      right
    )

  @classmethod
  def unit_xy(cls) -> "CartesianGrid":
    """
    Cartesian grid on the x-y plane with unit lengths in x and y.
    """
    return cls(f.ZERO_VECTOR, f.I_HAT + f.J_HAT)

  @classmethod
  def centered(
    cls,
    x: ebt.Scalar,
    y: ebt.Scalar
  ) -> "CartesianGrid":
    """
    Cartesian grid centered on the origin.
    """
    x = abs(float(x))
    y = abs(float(y))
    validate_length(x)
    validate_length(y)
    half_x = x * 0.5
    half_y = y * 0.5
    return cls(
      (-half_x, -half_y, 0.0),
      (half_x, half_y, 0.0)
    )

  def create(
      self,
      u: ebt.Parameter,
      v: ebt.Parameter
  ) -> FacePlane:
    fp = super().create(u, v, rho_u=0, rho_v=0)
    label = "cartesian_grid"
    fp.set_label(label)
    fp.quads.set_label(label)
    fp.edge_map.set_label(label)
    fp.grading_map.set_label(label)
    return fp


class HoopGrid(TransfiniteGrid):
  """
  Grid wrapped around a circle.
  """
  def __init__(
      self,
      radius_outer: ebt.Scalar = 1.0,
      radius_inner: ebt.Scalar = 0.5
  ):
    ro, ri = validate_radiuses(radius_outer, radius_inner)
    front = f.lerp([ri, 0.0, 0.0], [ro, 0.0, 0.0])
    back = front
    left = f.circle_ft(ri)
    right = f.circle_ft(ro)
    super().__init__(front, back, left, right)

  def create(
      self,
      r: ebt.Parameter,
      theta: ebt.Parameter,
      *,
      add_arcs: bool = True,
  ) -> FacePlane:
    rho_u = 0
    rho_v = 0.5 if add_arcs else 0
    hoop = super().create(
      u=r,
      v=theta,
      rho_u=rho_u,
      rho_v=rho_v,
      v_edge_type=edges.Arc
    )
    hoop.grading_map.path_aliases.update(r="front")
    hoop.grading_map.path_aliases.update(theta="left")
    label = "hoop_grid"
    hoop.set_label(label)
    hoop.quads.set_label(label)
    hoop.edge_map.set_label(label)
    hoop.grading_map.set_label(label)
    return hoop


def curve_chain_grid(  # noqa: PLR0915
    front: curve.CurveChain,
    back: curve.CurveChain,
    left: curve.CurveChain,
    right: curve.CurveChain
) -> FacePlane:
  """
  Create a face plane from four boundary curve chains. Non-uniform chains will result in blended UV parameters
  which may cause high non-orthogonality.
  """
  if front.num_points != back.num_points:
    msg = f"Node counts for front, back do not match, got ({front.num_points}, {back.num_points})"
    raise ValueError(msg)

  if left.num_points != right.num_points:
    msg = f"Node counts for left, right do not match, got ({left.num_points}, {right.num_points})"
    raise ValueError(msg)

  N_u = front.num_points
  N_v = left.num_points

  # Extract non-uniform knots
  u_front = front.parameters()
  u_back  = back.parameters()
  v_left  = left.parameters()
  v_right = right.parameters()

  # Define computational index vectors
  xi_grid = f.linspace01(N_u)
  eta_grid = f.linspace01(N_v)

  # Create parameter-space boundary functions for TFI
  uv_front_fn = lambda xi: np.column_stack((  # noqa: E731
    np.interp(xi, xi_grid, u_front), np.zeros_like(xi), np.zeros_like(xi)
  ))
  uv_back_fn = lambda xi: np.column_stack(( # noqa: E731
    np.interp(xi, xi_grid, u_back), np.ones_like(xi), np.zeros_like(xi)
  ))
  uv_left_fn = lambda eta: np.column_stack(( # noqa: E731
    np.zeros_like(eta), np.interp(eta, eta_grid, v_left), np.zeros_like(eta)
  ))
  uv_right_fn = lambda eta: np.column_stack(( # noqa: E731
    np.ones_like(eta), np.interp(eta, eta_grid, v_right), np.zeros_like(eta)
  ))

  # TFI blend in parameter space returns a callable function
  UVt = f.transfinite_surf(
      uv_front_fn,
      uv_back_fn,
      uv_left_fn,
      uv_right_fn,
      check_corners=False
  )

  # Get physical surface callable and evaluate final quad-ready grid
  St = f.transfinite_surf(
    front.node_parametrization(),
    back.node_parametrization(),
    left.node_parametrization(),
    right.node_parametrization(),
    check_corners=True
  )

  pts = []
  for xi in xi_grid:
    for eta in eta_grid:
      u, v, _ = UVt(xi, eta).flatten()
      pt = St(u, v)
      pts.append(pt)

  pts = f.array_3d(pts).reshape(-1, 3)
  fp = CartesianGrid.unit_xy().create(f.linspace01(N_u), f.linspace01(N_v))
  fp.points = pts

  front_name = front.name or "front"
  back_name = back.name or "back"
  left_name = left.name or "left"
  right_name = right.name or "right"

  fp.quads.rename_boundary("front", front_name)
  fp.quads.rename_boundary("back", back_name)
  fp.quads.rename_boundary("left", left_name)
  fp.quads.rename_boundary("right", right_name)

  # Synchronize edges
  fp.edge_map.define_path("front", front.edges)
  fp.edge_map.define_path("back", back.edges)
  fp.edge_map.define_path("left", left.edges)
  fp.edge_map.define_path("right", right.edges)

  edge_iter = chain(
    front.edges,
    back.edges,
    left.edges,
    right.edges
  )

  ins_iter = chain(
    fp.edge_map.yield_path_instructions("front"),
    fp.edge_map.yield_path_instructions("back"),
    fp.edge_map.yield_path_instructions("left"),
    fp.edge_map.yield_path_instructions("right")
  )

  for ins, edge in zip(ins_iter, edge_iter, strict=True):
    if edge is None:
      continue
    element_id, corner = ins.wire_address()
    fp.define_edge(edge, element_id, corner)

  label = "curve_chain_grid"
  fp.set_label(label)
  fp.quads.set_label(label)
  fp.edge_map.set_label(label)
  fp.grading_map.set_label(label)
  return fp



if __name__ == "__main__":
  pass
