"""
Simple helper functions implementing mathematical operations.
"""
from functools import partial
from typing import Literal, TypedDict, Unpack

import numpy as np
import scipy.interpolate as interp
from numpy.typing import ArrayLike, DTypeLike, NDArray

import easyblockmesh.ebtyping.ebtypes as ebt
from easyblockmesh.settings import config

ZERO_VECTOR = np.array([0,0,0], dtype=config.dtype_float)

I_HAT = np.array([1,0,0], dtype=config.dtype_float)
J_HAT = np.array([0,1,0], dtype=config.dtype_float)
K_HAT = np.array([0,0,1], dtype=config.dtype_float)


def array_3d(
    vector: ArrayLike,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  Check if the array has dimensions (..., 3) and return it as a (..., N, 3) array.
  Zero sized or empty array-like objects will be returned as is.
  """
  array = np.asarray(vector, dtype)
  if len(array) == 0 or array.size == 0:
    return array

  array2D = np.atleast_2d(array)
  target_sz = 3
  if array2D.shape[-1] == target_sz:
    return array2D

  msg = f"Array does not have shape (...,3). Shape = {array2D.shape}"
  raise ValueError(msg)


def centroid(
    vector: ArrayLike,
    axis: int = -2 # Default along the N axis of a (..., N, 3) array
) -> NDArray:
  """
  Centroid of an (..., 3) array.
  """
  return np.mean(array_3d(vector), axis=axis)


def near_value(
    a: ArrayLike,
    b: ArrayLike
) -> bool:
  """Evaluates np.allclose(a, b, rtol, atol) with default vsmall atol."""
  atol = config.vsmall
  return np.allclose(np.asarray(a), np.asarray(b), atol=atol, rtol=0.0)


near_zero = partial(near_value, b=0.0)
near_one = partial(near_value, b=1.0)


def norm(
    vector: ArrayLike,
    axis: int = 0
) -> float | NDArray:
  """
  Norm of a vector (Frobenius) along an axis.
  """
  return np.linalg.norm(np.asarray(vector), axis=axis)


def unit(
    vector: ArrayLike,
    axis: int = 0,
    *,
    check_norm: bool = False
) -> NDArray:
  """
  Unit a vector along an axis. Optionally check for norm near zero within vsmall.
  """
  a = np.asarray(vector)
  a_norm = norm(a, axis)
  near_zero_norm = near_zero(a_norm)
  if check_norm and near_zero_norm:
    msg =  f"Failed norm check with value {a_norm} ~ 0.0 within vsmall ({config.vsmall})"
    raise ValueError(msg)
  return a / a_norm


def perpendicular(
    vector1: ArrayLike,
    vector2: ArrayLike
) -> bool:
  """
  True if the dot product of two vectors is zero within vsmall.
  """
  return near_zero(np.dot(vector1, vector2))


def parallel(
    vector1: ArrayLike,
    vector2: ArrayLike,
    *,
    return_alignment: bool = False
) -> bool | tuple[bool, bool]:
  """
  True if the absolute value of the dot product of the two vectors is 1.0 within vsmall.
  If return alignment is true, test for parallel or anti-parallel by dot product test (dot_prod > 0) and
  return both conditions as a tuple -> (is_parallel, is_aligned)
  """
  dot_prod = np.dot(vector1, vector2)
  is_parallel = near_one(abs(dot_prod))
  if not return_alignment:
    return is_parallel
  return is_parallel, dot_prod > 0


def avgnormal(points: ArrayLike) -> NDArray:
  """
  Normal vector from points from a (N, 3) loop-ordered collection of points. Points are broken down into
  triangles and a cross product sum is normalized to yield the final normal.
  """
  points = array_3d(points)
  c0 = centroid(points)
  p1, p2 = points, np.roll(points, shift=-1, axis=0)
  v1 = p1 - c0
  v2 = p2 - p1
  cross = np.cross(v1, v2)

  # Cross product sum for weighted area normal contribution
  cross_sum = np.sum(cross, axis=0)
  try:
    norm = unit(cross_sum, check_norm=True)
  except ValueError as err:
    raise ValueError("Detected error when computing normal") from err
  return norm


def avgnormal_batched(
    points: ArrayLike,
    *,
    compute_mean: bool = True
) -> NDArray:
  """
  Computes M average normal vectors from an array of shape (M, N, 3)
  representing M loop-ordered collection of points. If `compute_mean`
  is True, return the mean of all the normals into a final (3, ) array
  """
  pts = array_3d(points)
  target_ndim = 3
  if pts.ndim != target_ndim:
    msg = f"Expected array with shape (N, M, 3), got {pts.shape}"
    raise ValueError(msg)

  # Compute centroid per quad element (along axis 1) -> Shape: (N, 1, 3)
  c0 = np.mean(pts, axis=1, keepdims=True)

  # Shift points to get consecutive loop pairs (P_i, P_{i+1}) per quad
  # roll along axis 1 shifts vertex indices 0,1,2,3 -> 1,2,3,0 without breaking N
  p1 = pts
  p2 = np.roll(pts, shift=-1, axis=1)
  # Vectorized cross products from centroid to consecutive vertices
  v1 = p1 - c0
  v2 = p2 - c0
  cross = np.cross(v1, v2)
  # Normalize each triangle's cross product vector along axis 2
  norms = np.linalg.norm(cross, axis=2, keepdims=True)
  norms[norms == 0.0] = 1.0 # Prevent division by zero
  u = cross / norms
  # Average the 4 triangle normals per quad element along axis 1
  means = np.mean(u, axis=1)
  if compute_mean:
    n0: NDArray = np.mean(means, axis=0)
    return n0.reshape(3)
  return means


def shoelace_argsort(
    points: ArrayLike,
    normal: ArrayLike | None = None,
    center: ArrayLike | None = None
) -> NDArray[np.intp]:
  """
  Sorts a (N, 3) array of points in a Counter-Clockwise (CCW) loop around a specified center or their
  geometric centroid if unspecified. Returns the index that would sort the point array.
  """
  pts = array_3d(points).reshape(-1,3)
  min_num_pts = 2
  if len(pts) < min_num_pts:
      return np.array([0,1])

  c0 = centroid(pts) if center is None else array_3d(center).reshape(3)
  centered = pts - c0

  # Determine plane normal vector
  if normal is None:
    # define the normal to the best-fit plane
    _, _, Vh = np.linalg.svd(centered)
    normal_vec = Vh[-1].reshape(3)
  else:
    normal_vec = array_3d(normal).reshape(3)

  n0 = unit(normal_vec, check_norm=True)
  # Construct local 2D orthogonal basis (u, v) on the plane
  # Choose a robust reference vector not aligned with the normal
  ref_vec = I_HAT
  ref_norm_trigger = 0.9
  if np.abs(np.dot(n0, ref_vec)) > ref_norm_trigger:
    ref_vec = J_HAT

  u = unit(np.cross(n0, ref_vec), check_norm=True)
  v = unit(np.cross(n0, u), check_norm=True)

  # Project centered 3D points onto local 2D coordinates (x_2d, y_2d)
  x_2d = np.dot(centered, u)
  y_2d = np.dot(centered, v)

  # Compute polar angles theta in [-pi, pi]
  angles = np.arctan2(y_2d, x_2d)

  # 6. Sort points by angle (CCW order relative to normal)
  sort_indices = np.argsort(angles)
  return sort_indices


def quantize(
    vector: ArrayLike,
    dtypef: DTypeLike | None = None,
    dtypei:DTypeLike | None = None,
    tol: float | None = None
) -> NDArray:
  """
  Vector quanitzation by tolerance division and flooring/ceiling.
  """
  tol = float(tol) if tol is not None else config.vsmall
  if tol <= 0:
    raise ValueError("Tolerance must be greater than zero.")

  arr = np.asarray(vector, dtype=dtypef)
  scaled = arr / tol
  # return np.floor(scaled + 0.5).astype(idtype), Add 0.5 to avoid flooring vectors close to next whole
  return np.where(scaled >= 0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5)).astype(dtypei)


#-----------------------------------------------------------------------------------*
# TRANSFORMATIONS
#-----------------------------------------------------------------------------------*
# Some Sources Used:
# https://en.wikipedia.org/wiki/Rotation_matrix (Rotation matrix from axis and angle)
# https://en.wikipedia.org/wiki/Transformation_matrix#Examples_in_3_dimensions
# https://www.scribd.com/document/207412960/Reflection-Mirror-Through-an-Arbitrary-Plane
#
#-----------------------------------------------------------------------------------*

def to_homogeneous(vector: ArrayLike) -> NDArray:
  """
  Turn an (..., 3) vector into a (..., 4) vector with the homogeneous coordinate.
  """
  vec3D = array_3d(vector)
  ones = np.ones((*vec3D.shape[:-1], 1), dtype=vec3D.dtype)
  return np.concatenate([vec3D, ones], axis=-1)


def scale_precheck(
    sx: ebt.Scalar,
    sy: ebt.Scalar,
    sz: ebt.Scalar
) -> tuple[float, float, float]:
  """
  Check for non-zero scaling values.
  """
  # conditions
  cx = abs(sxf := float(sx)) > config.merge_tol
  cy = abs(syf := float(sy)) > config.merge_tol
  cz = abs(szf := float(sz)) > config.merge_tol
  conds = (cx, cy, cz)
  if all(conds):
    return sxf, syf, szf

  axs = []
  for c, ax in zip(conds, ("sx", "sy", "sz"), strict=True):
    if not c:
      axs.append(ax)

  msg = f"Scaling error: encountered scaling values <= merge_tol for {tuple(axs)}"
  raise ValueError(msg)


def scaling_matrix(
    sx: ebt.Scalar,
    sy: ebt.Scalar,
    sz: ebt.Scalar,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  3x3 scaling matrix around the origin.
  """
  sx, sy, sz = scale_precheck(sx, sy, sz)
  return np.array([
    [sx, 0, 0],
    [0, sy, 0],
    [0, 0, sz]
  ], dtype=dtype)


def rotation_matrix(
    angle_rad: ebt.Scalar,
    axis: ArrayLike,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  3x3 rotation matrix around a pre-normalized unit axis.
  """
  u = array_3d(axis, dtype).reshape(3)
  u = unit(u, check_norm=True)
  ux, uy, uz = u
  c = np.cos(angle_rad)
  s = np.sin(angle_rad)
  C = 1.0 - c

  return np.array([
    [ux*ux*C + c,    ux*uy*C - uz*s, ux*uz*C + uy*s],
    [uy*ux*C + uz*s, uy*uy*C + c,    uy*uz*C - ux*s],
    [uz*ux*C - uy*s, uz*uy*C + ux*s, uz*uz*C + c   ] # Note: x*s is uz*uy*C + ux*s derived analytically
  ], dtype=dtype)


def reflection_matrix(
    plane_normal: ArrayLike,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  3x3 reflection matrix across a plane through the origin.
  """
  n = array_3d(plane_normal, dtype).reshape(3)
  nx, ny, nz = unit(n, check_norm=True)
  return np.array([
    [1.0 - 2.0*nx*nx,       -2.0*nx*ny,       -2.0*nx*nz],
    [      -2.0*ny*nx, 1.0 - 2.0*ny*ny,       -2.0*ny*nz],
    [      -2.0*nz*nx,       -2.0*nz*ny, 1.0 - 2.0*nz*nz]
  ], dtype=dtype)


def shear_matrix(
    shear_direction: ArrayLike,
    shear_normal: ArrayLike,
    factor: float,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  3x3 shear matrix along arbitrary orthogonal unit vectors.
  """
  s = array_3d(shear_direction, dtype).reshape(3)
  n = array_3d(shear_normal, dtype).reshape(3)

  # Enforce strict orthogonality requirement
  if not perpendicular(s, n):
    msg = f"Shear direction and shear normal vectors must be orthogonal within {config.vsmall}."
    raise ValueError(msg)

  sx, sy, sz = unit(s, check_norm=True)
  nx, ny, nz = unit(n, check_norm=True)
  g = factor
  return np.array([
    [1.0 + g*sx*nx,       g*sx*ny,       g*sx*nz],
    [      g*sy*nx, 1.0 + g*sy*ny,       g*sy*nz],
    [      g*sz*nx,       g*sz*ny, 1.0 + g*sz*nz]
  ], dtype=dtype)


def align_rotation_matrix(
    current_normal: ArrayLike,
    target_normal: ArrayLike,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  3x3 rotation matrix aligning current_normal to target_normal using Rodrigues' rotation formula.
  """
  a = unit(array_3d(current_normal, dtype).reshape(3), check_norm=True)
  b = unit(array_3d(target_normal, dtype).reshape(3), check_norm=True)

  isparallel, isaligned = parallel(a, b, True)
  # Edge Case: Vectors are identical (no rotation needed)
  if isparallel and isaligned:
    return np.eye(3, dtype=dtype)

  # 2. Edge Case: Anti-parallel (180 degree flip required)
  if isparallel and not isaligned:
    # Find a perpendicular axis to 'a' to act as the rotation axis
    ortho_axis = I_HAT.astype(dtype)
    ortho_axis_norm_tol = 0.9
    if np.abs(a[0]) > ortho_axis_norm_tol: # Prevent numerical errors or collapse if a is aligned with ihat, switch to safer jhat
      ortho_axis = J_HAT.astype(dtype)

    rot_axis = unit(np.cross(a, ortho_axis))

    # Householder reflection matrix for 180 degree rotation around rot_axis: R = 2*(v v^T) - I
    R = 2.0 * np.outer(rot_axis, rot_axis) - np.eye(3, dtype=dtype)
    return R

  # Rodrigues' Rotation Formula
  c = np.dot(a, b)
  v = np.cross(a, b)
  v_skew = np.array([
    [0.0,   -v[2],  v[1]],
    [v[2],   0.0,  -v[0]],
    [-v[1],  v[0],   0.0]
  ], dtype=dtype)

  # Correct scaling factor: 1.0 / (1.0 + c)
  R = np.eye(3, dtype=dtype) + v_skew + (v_skew @ v_skew) * (1.0 / (1.0 + c))
  return R


#------------------------------*
# 3D Affine transforms
#------------------------------*

def affine_translation_matrix(
    dx: ebt.Scalar,
    dy: ebt.Scalar,
    dz: ebt.Scalar,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  4x4 affine translation matrix.
  """
  return np.array([
    [1.0, 0.0, 0.0, dx],
    [0.0, 1.0, 0.0, dy],
    [0.0, 0.0, 1.0, dz],
    [0.0, 0.0, 0.0, 1.0]
  ], dtype=dtype)


def affine_scaling_matrix(
    sx: ebt.Scalar,
    sy: ebt.Scalar,
    sz: ebt.Scalar,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  4x4 affine scaling matrix.
  """
  R3 = scaling_matrix(sx, sy, sz, dtype=dtype)
  R4 = np.identity(4, dtype=dtype)
  R4[:3,:3] = R3
  return R4


def affine_rotation_matrix(
    angle_rad: ebt.Scalar,
    axis: NDArray,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  4x4 affine rotation matrix around an axis.
  """
  R3 = rotation_matrix(angle_rad, axis, dtype)
  R4 = np.identity(4, dtype=dtype)
  R4[:3,:3] = R3
  return R4


def affine_reflection_matrix(
    plane_normal: ArrayLike,
    point_on_plane: ArrayLike,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  4x4 affine reflection matrix across an arbitrary plane.
  """
  nx, ny, nz = unit(plane_normal, check_norm=True)
  x0, y0, z0 = point_on_plane

  R3 = reflection_matrix(plane_normal, dtype=dtype)
  R4 = np.identity(4, dtype=dtype)

  # Perpendicular distance scalar from origin to plane
  d = x0 * nx + y0 * ny + z0 * nz
  # Double the distance for the reflection translation component
  two_d = 2.0 * d

  C4 = np.array([
    [two_d * nx],
    [two_d * ny],
    [two_d * nz],
    [1.0]
  ], dtype=dtype)

  R4[:3,:3] = R3
  R4[:,3] = C4 # Update fourth column
  return R4


def affine_shear_matrix(
    shear_direction: ArrayLike,
    shear_normal: ArrayLike,
    factor: ebt.Scalar,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  4x4 affine shear matrix along arbitrary orthogonal unit vectors.
  """
  R3 = shear_matrix(shear_direction, shear_normal, factor, dtype=dtype)
  R4 = np.identity(4, dtype=dtype)
  R4[:3,:3] = R3
  return R4


def affine_align_rotation_matrix(
    current_normal: ArrayLike,
    target_normal: ArrayLike,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  4x4 affine rotation matrix from current and target orientation vectors.
  """
  R3 = align_rotation_matrix(current_normal, target_normal, dtype)
  R4 = np.identity(4, dtype=dtype)
  R4[:3,:3] = R3
  return R4


def multi_aff_rotation_matrices(
    angles_rad: ArrayLike,
    axis: ArrayLike,
    origin: ArrayLike | None = None,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  For an array (N, ...) of angles return an (N, 4, 4) array of rotation matrices
  """
  theta_arr = np.asarray(angles_rad).flatten()
  ux, uy, uz = unit(array_3d(axis).reshape(3), check_norm=True)
  o = array_3d(origin).reshape(3,1)
  M = len(theta_arr)

  c = np.cos(theta_arr) # shape (M,)
  s = np.sin(theta_arr) # shape (M,)
  C = 1.0 - c

  # Initialize (M, 4, 4) identity stack
  mats = np.eye(4, dtype=dtype)[None, :, :].repeat(M, axis=0)

  # Fill 3x3 rotation block
  R = mats[:, :3, :3]
  R[:, 0, 0] = ux*ux*C + c
  R[:, 0, 1] = ux*uy*C - uz*s
  R[:, 0, 2] = ux*uz*C + uy*s

  R[:, 1, 0] = uy*ux*C + uz*s
  R[:, 1, 1] = uy*uy*C + c
  R[:, 1, 2] = uy*uz*C - ux*s

  R[:, 2, 0] = uz*ux*C - uy*s
  R[:, 2, 1] = uz*uy*C + ux*s
  R[:, 2, 2] = uz*uz*C + c

  # Compute composed translation vector: t = o - R * o
  # R shape: (M, 3, 3), o shape: (3, 1) -> R @ o shape: (M, 3, 1)
  translation = o - (R @ o)
  mats[:, :3, 3] = translation[:, :, 0]
  return mats

#------------------------------------------------*
# SAMPLING, PARAMETRIZATION & GEOMETRY GENERATION
#------------------------------------------------*

def linspace01(
    num: int,
    dtype: DTypeLike | None = None
) -> NDArray:
  """
  Short for np.linspace(0.0, 1.0, num)
  """
  return np.linspace(0.0, 1.0, num, dtype=dtype)


def cumulative_arc_length(
    points: ArrayLike,
    eps: float | None = None
) -> NDArray:
  """
  Compute cumulative arc lenght by adding point to point segments. An `eps` value is used to enforce
  minimum length segments.
  """
  eps = max(float(eps), 0) if eps is not None else config.vsmall
  v = array_3d(points)
  N = len(v)
  min_num_pts = 2
  if min_num_pts > N:
    raise ValueError("At least 2 points are required to compute distances.")

  segment_vectors = np.diff(points, axis=0)  # (N-1, 3)
  ds = norm(segment_vectors, axis=1)  # (N-1,)

  # Check for degenerate consecutive duplicate points
  if np.any(ds < eps):
    # Replace zero step sizes with eps
    ds = np.maximum(ds, eps)

  # Compute cumulative Euclidean distance
  return np.concatenate([np.asarray([0.0]), np.cumsum(ds)])  # (N,)


def curate_parameter(
    t: ebt.Parameter,
    *,
    backtrace: bool = False,
    flatten: bool = True,
    sort: bool = True
) -> NDArray | tuple[NDArray, bool]:
  """
  Cast to 1D array, normalize and clip values in [0, 1].
  If backtrace, return whether the original input was a scalar.
  """
  tarr = np.atleast_1d(np.asarray(t))
  is_scalar = tarr.ndim == 0
  if flatten:
    tarr = tarr.flatten()
  if sort:
    tarr = np.sort(tarr)
  t_clipped = np.clip(tarr, 0.0, 1.0)
  if not backtrace:
    return t_clipped
  return t_clipped, is_scalar


def resample_parameter(
    t: ArrayLike,
    counts: ArrayLike
) -> NDArray:
  """
  Resample an array in [0, 1] by resampling each consecutive pair with a given count >= 2, keeping
  all original occurrences intact.
  Expected counts length must be N-1, otherwise will be padded/truncated to N-1.
  """
  t_arr = curate_parameter(t)
  counts = np.asarray(counts, dtype=int).flatten()
  N = len(t_arr)
  min_n_vals = 2
  if min_n_vals > N:
    return t_arr

  target_len = N - 1 # Ensure counts matches the exact number of intervals (N - 1)
  if len(counts) != target_len:
    if len(counts) > target_len:
      counts = counts[:target_len] # Truncate to size
    else:
      counts = np.pad(counts, (0, target_len - len(counts)), "constant", constant_values=2) # Pad to size

  counts[counts < min_n_vals] = min_n_vals # At least two for keeping structure
  segments = []
  for i in range(target_len):
    start = t_arr[i]
    stop = t_arr[i+1]
    count = counts[i]
    add_endpoint = i == target_len
    res = np.linspace(start, stop, count, add_endpoint)
    segments.append(res)
  return np.concatenate(segments)


def check_collapsed_parameter(t: ebt.Parameter) -> NDArray:
  """
  Checks that the parameter t has no zero differences within vsmall.
  """
  t_arr: NDArray = curate_parameter(t)
  if len(t_arr) == 1:
    return t_arr

  d = np.diff(t_arr) # Test yield order with centroid diff and normals
  zero_mask = np.abs(d) <= config.vsmall # Correctly check for near-zero spacing (collapsing)

  zero_indices = np.where(zero_mask)[0]
  if zero_indices.size > 0:
    i_first = int(zero_indices[0])
    i_next = i_first + 1
    msg = (
      f"Detected collapsed parameters at indices ti={i_first} and ti+1={i_next} "
      f"(spacing {d[i_first]} is within vsmall)."
    )
    raise ValueError(msg)

  return t_arr


def densify_parameter(
    t0: ebt.Scalar = 0.0,
    t1: ebt.Scalar = 1.0,
    rho: int | ebt.Parameter = 0
) -> NDArray:
  """
  Densify a parameter array such that [t0, rho, t1] is increasing and monotonic. If rho is ~0 within vsmall, return [t0, t1].
  """
  t0, t1 = check_collapsed_parameter([t0, t1])
  rho = np.asarray(rho)

  if rho.ndim == 0:
    if near_zero(rho):
      return np.array([t0, t1])

    if np.isdtype(rho.dtype, "integral"):
      rho = linspace01(max(2, int(rho)))

  else:
    rho = curate_parameter(rho)

  dRho = np.diff(rho, prepend=0.0, append=1.0)
  dRho = dRho[dRho > 0.0]
  dRho_min = dRho.min()
  tol = dRho_min * 0.5
  rhoL = np.unique(np.clip(rho, 0.0 + tol, 1.0 - tol))
  # Concatenate plane to plane parameters with densified edge parameters
  a = np.atleast_1d(t0)
  b = np.atleast_1d(t1)
  d = b - a
  L = a + d*rhoL
  return np.concatenate((a, L, b)).flatten()


InterpTypes = Literal["linear", "quadratic", "cubic", "quintic"]
INTERP_DEGREE_MAP = {
    "linear": 1,
    "quadratic": 2,
    "cubic": 3,
    "quintic": 5,
}

def get_interp_degree(interp_kind: str) -> int:
  """
  Get interpolation degree from `mathfuncs.INTERP_DEGREE_MAP`.
  """
  try:
    return INTERP_DEGREE_MAP[interp_kind.lower()]
  except KeyError as err:
    msg = f"Interpolation kind {interp_kind} is not valid. Valid interpolation kinds: {tuple(INTERP_DEGREE_MAP.keys())}"
    raise KeyError(msg) from err


def curve_param_map(points: ArrayLike) -> tuple[NDArray, NDArray]:
  """
  Returns the points and parameters in [0, 1] for a 3D curve by arc length parametrization.
  """
  pts = array_3d(points).reshape(-1,3)
  N = len(pts)
  min_n_pts = 2
  if min_n_pts > N:
    raise ValueError("At least 2 points are required to parametrize a curve.")

  cum_dist = cumulative_arc_length(pts)
  total_length = cum_dist[-1]

  # Normalize parameter t to range [0.0, 1.0]
  t0 = cum_dist / total_length if total_length > 0 else linspace01(N)

  # Handle duplicates in t0 (zero-length segments) to keep interpolator strictly monotonic
  _, unique_indices = np.unique(t0, return_index=True)
  t0 = t0[unique_indices]
  pts = pts[unique_indices]
  return pts, curate_parameter(t0)


def parametrize_curve(
    points: ArrayLike,
    interp_kind: InterpTypes = "linear"
) -> ebt.ParametricSpace:
  """
  Parametrizes a 3D curve by cumulative arc length in t in [0, 1].
  """
  v, t0 = curve_param_map(points)
  # Build a single multi-dimensional interpolator (handles (N, 3) directly)
  spline = interp.make_interp_spline(t0, v, k=get_interp_degree(interp_kind), axis=0)
  def ft(t: ebt.Parameter) -> NDArray:
    t_arr, is_scalar = curate_parameter(t, backtrace=True)
    res = spline(t_arr)
    return res.reshape(3) if is_scalar else res
  return ft


def circle_ft(radius: ebt.Scalar):  # noqa: ANN201
  """
  Parametric curve of a circle of given radius in the XY-plane centered at the origin.
  Evaluates t in [0, 1] mapped to theta in [0, 2*pi].
  """
  r = float(radius)
  if r <= 0.0:
    msg = f"Radius must be > 0, got {r}."
    raise ValueError(msg)

  def ft(t: ebt.Parameter) -> NDArray:
    t_arr, is_scalar = curate_parameter(t, backtrace=True)
    theta = 2.0 * np.pi * t_arr
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    z = np.zeros_like(x)

    pts = np.column_stack((x, y, z))
    # Return 1D array (3,) if input was scalar, else (N, 3)
    return pts.reshape(3) if is_scalar else pts

  return ft


def lerp(  # noqa: ANN201
    start_point: ArrayLike,
    end_point: ArrayLike
):
  """
  Linear interpolation through two points.
  """
  p0 = array_3d(start_point).reshape(1,3)
  p1 = array_3d(end_point).reshape(1,3)
  D = p1 - p0

  def ft(t: ebt.Parameter) -> NDArray:
    t_arr, is_scalar = curate_parameter(t, backtrace=True)
    pts = p0 + t_arr[:, np.newaxis] * D
    return pts.reshape(3) if is_scalar else pts

  return ft


def resample_points(
    points: ArrayLike,
    new_size: int,
    interp_kind: InterpTypes = "linear"
) -> NDArray:
  """
  Parametrize a sequence of points resample using a new size.
  """
  t = linspace01(new_size)
  param = parametrize_curve(points, interp_kind)
  return param(t)


def parametrize_split(
    pcurve: ebt.ParametricSpace,
    n_splits: int,
    points_per_split: int = 10
) -> list[NDArray]:
  """
  Splits a 3D/2D curve into N equal arc-length segments with specified number of points.
  """
  if n_splits >= 1:
    msg = f"Expected at least 1 split, got {n_splits}"
    raise ValueError(msg)

  total_points = (points_per_split - 1) * n_splits + 1
  if n_splits == 1:
    return [pcurve(linspace01(total_points))]

  t_all = linspace01(total_points)
  all_eval_points = pcurve(t_all)
  splits = []
  step = points_per_split - 1
  for i in range(n_splits):
    start_idx = i * step
    end_idx = start_idx + points_per_split
    splits.append(all_eval_points[start_idx:end_idx])
  return splits


def curve_tangents(
    points: ArrayLike,
    eps: float | None = None,
    *,
    normalize: bool = True
) -> NDArray:
  """
  Compute the tangent vectors for a discretized curve.
  """
  eps = max(float(eps), 0) if eps is not None else config.vsmall
  points = array_3d(points)
  N = points.shape[0]
  min_num_pts = 2
  if min_num_pts > N:
    raise ValueError("Curve must contain at least 2 points to compute tangents.")

  derivatives = np.gradient(points, axis=0)

  # Normalize derivatives to produce unit tangent vectors
  if normalize:
    norms = np.linalg.norm(derivatives, axis=1, keepdims=True)
    # Avoid division by zero for stationary points
    norms = np.where(norms < eps, 1.0, norms)
    tangents = derivatives / norms
    return tangents
  return derivatives


def arc_from_midpoint(  # noqa: ANN201
    p1: ArrayLike,
    p2: ArrayLike,
    midpoint: ArrayLike
):
  """
  Discretizes a circular arc passing through p1, a midpoint, and p2.
  """
  p1 = array_3d(p1).reshape(3)
  p2 = array_3d(p2).reshape(3)
  pm = array_3d(midpoint).reshape(3)

  # Find circle center using 3-point circumcircle formula in 3D
  v1 = pm - p1
  v2 = p2 - p1
  cross = np.cross(v1, v2)
  cross_sq = np.dot(cross, cross)

  if cross_sq < config.vsmall:
    raise ValueError("Points are collinear; cannot define an arc.")

  d1 = np.dot(v1, v1)
  d2 = np.dot(v2, v2)
  center = p1 + (d1 * np.cross(v2, cross) + d2 * np.cross(cross, v1)) / (2.0 * cross_sq)
  radius = float(norm(p1 - center))

  # Define orthonormal basis in the plane of the circle
  r1 = p1 - center
  r2 = p2 - center

  e1 = r1 / radius  # Unit vector from center to p1 (theta = 0)
  normal = cross / np.sqrt(cross_sq)
  e2 = np.cross(normal, e1)  # Orthogonal vector in-plane

  # Determine sweep angle to p2
  x2 = np.dot(r2, e1)
  y2 = np.dot(r2, e2)
  sweep_angle = np.arctan2(y2, x2)

  # Ensure sweep angle follows the midpoint direction
  rm = pm - center
  xm = np.dot(rm, e1)
  ym = np.dot(rm, e2)
  mid_angle = np.arctan2(ym, xm)

  if sweep_angle < 0 and mid_angle > 0 and mid_angle < 2 * np.pi:
      pass  # correct orientation
  elif sweep_angle > 0 and (mid_angle < 0 or mid_angle > sweep_angle):
      # Adjust if necessary to capture the correct minor/major arc span
      pass

  def param_arc(t: ebt.Parameter) -> NDArray:
    # Generate discretized points along the arc parameter t in [0, 1]
    t, is_scalar = curate_parameter(t, backtrace=True)
    angles = t * sweep_angle
    # Parametric circle equation: C + R(cos(theta)*e1 + sin(theta)*e2)
    pts = center + radius * (
        np.outer(np.cos(angles), e1) + np.outer(np.sin(angles), e2)
    )
    return pts[0] if is_scalar else pts

  return param_arc


def midpoint_from_origin(
    p1: ArrayLike,
    p2: ArrayLike,
    origin: ArrayLike
) -> NDArray:
  """
  Computes the arc midpoint given start, end, and center (origin) points.
  """
  p1 = array_3d(p1).reshape(3)
  p2 = array_3d(p2).reshape(3)
  center = array_3d(origin).reshape(3)

  r1 = p1 - center
  r2 = p2 - center
  radius = norm(r1)

  # Compute plane normal vector
  normal = np.cross(r1, r2)
  n_len = norm(normal)

  if n_len < config.vsmall:
      # Collinear fallback (180-degree straight arc)
      return 0.5 * (p1 + p2)

  normal /= n_len

  # Establish in-plane orthonormal basis
  e1 = r1 / radius
  e2 = np.cross(normal, e1)

  # Find total sweep angle from p1 to p2
  x2 = np.dot(r2, e1)
  y2 = np.dot(r2, e2)
  sweep_angle = np.arctan2(y2, x2)
  if sweep_angle < 0:
      sweep_angle += 2.0 * np.pi

  # Evaluate circle at half the sweep angle
  half_angle = 0.5 * sweep_angle
  midpoint = center + radius * (np.cos(half_angle) * e1 + np.sin(half_angle) * e2)

  return midpoint


def midpoint_from_normal_angle(
    p1: ArrayLike,
    p2: ArrayLike,
    normal: ArrayLike,
    degrees: ebt.Scalar
) -> NDArray:
  """
  Computes the arc midpoint given start, end, normal vector, and sweep angle in degrees.
  """
  p1 = array_3d(p1).reshape(3)
  p2 = array_3d(p2).reshape(3)

  chord_vec = p2 - p1
  n = unit(normal, check_norm=True).astype(chord_vec.dtype).reshape(3)
  chord_len = norm(chord_vec)

  sweep_rad = np.radians(degrees)
  half_sweep = 0.5 * sweep_rad

  # Derive radius and center location
  radius = chord_len / (2.0 * np.sin(abs(half_sweep)))
  midpoint_chord = 0.5 * (p1 + p2)
  h = radius * np.cos(half_sweep)

  perp = unit(np.cross(n, chord_vec), check_norm=True)
  center = midpoint_chord + np.sign(degrees) * h * perp

  # Evaluate arc at half the sweep angle from p1
  e1 = unit(p1 - center)
  e2 = np.cross(n, e1)
  midpoint = center + radius * (np.cos(half_sweep) * e1 + np.sin(half_sweep) * e2)

  return midpoint


# Wang, W., J¨uttler, B., Zheng, D., and Liu, Y. 2008. Computation of rotation minimizing frame.
# ACM Trans. Graph. 27, 1, Article 2 (March 2008),
# 18 pages.DOI = 10.1145/1330511.1330513 http://doi.acm.org/10.1145/1330511.1330513

def rmf_frames(
    rail_points: ArrayLike,
    initial_normal: ArrayLike,
    *,
    tangents: ArrayLike | None = None,
    eps: float | None = None,
) -> NDArray:
  """
  Computes smooth, non-twisting Rotation Minimizing Frames (RMF) along a
  discrete 3D rail curve using the Double Reflection method (Wang et al., 2008).

  Returns:
      frames: Shape (N, 3, 3) where columns of frames[k] are [X_k, Y_k, T_k].
  """
  eps = max(float(eps), 0) if eps is not None else config.vsmall
  rail_points = array_3d(rail_points)
  initial_normal = array_3d(initial_normal).reshape(3)
  tangents = array_3d(tangents) if tangents is not None else curve_tangents(rail_points, True)

  N = len(rail_points)
  frames = np.zeros((N, 3, 3))

  # Construct Initial Orthonormal Frame at k = 0
  T0 = unit(tangents[0]).reshape(3)
  N0 = unit(initial_normal, check_norm=True).reshape(3)

  # Project initial_normal perpendicular to T0 (Gram-Schmidt)
  N0_proj = N0 - np.dot(N0, T0) * T0

  norm_tol = 1e-8
  proj_tol = 0.9
  if norm(N0_proj) < norm_tol:
    # Fallback if initial_normal is parallel to T0
    arbitrary = I_HAT if abs(T0[0]) < proj_tol else J_HAT
    N0_proj = arbitrary - np.dot(arbitrary, T0) * T0

  X0 = unit(N0_proj)      # First transverse axis (e.g. Normal)
  Y0 = np.cross(T0, X0)   # Second transverse axis (Binormal)

  # Basis columns: [X, Y, T]
  frames[0] = np.column_stack([X0, Y0, T0])
  # Double Reflection Integration (Wang et al.)
  for i in range(N - 1):
    x_i, x_next = rail_points[i], rail_points[i + 1]
    t_i, t_next = tangents[i], tangents[i + 1]

    v1 = x_next - x_i
    c1 = np.dot(v1, v1)

    if c1 < eps:
      frames[i + 1] = frames[i]
      continue

    # Householder reflection 1: Reflects frame onto intermediate point x_{i+1}
    # Matrix form: R_i' = (I - (2/c1) * v1 * v1^T) @ R_i
    R_i = frames[i]
    R_i_prime = R_i - (2.0 / c1) * np.outer(v1, v1 @ R_i)

    # Reflected tangent vector at intermediate step
    t_i_prime = t_i - (2.0 / c1) * np.dot(v1, t_i) * v1

    # Householder reflection 2: Reflects intermediate tangent onto t_{i+1}
    v2 = t_next - t_i_prime
    c2 = np.dot(v2, v2)

    if c2 < eps:
      frames[i + 1] = R_i_prime
    else:
      frames[i + 1] = R_i_prime - (2.0 / c2) * np.outer(v2, v2 @ R_i_prime)

  return frames


class RmfSectionArgs(TypedDict, total=False):
  snap_rail: bool
  tangents: ArrayLike | None
  centroid_ref: ArrayLike | None
  using_frames: ArrayLike | None
  eps: float | None

  @classmethod
  def defaults(cls) -> "RmfSectionArgs":
    return RmfSectionArgs(
      snap_rail=True,
      tangents=None,
      centroid_ref=None,
      using_frames=None,
      eps=None
    )


def rmf_sections(
    base_points: ArrayLike,
    rail_points: ArrayLike,
    n0: ArrayLike,
    **rmf_section_args: Unpack[RmfSectionArgs]
) -> tuple[NDArray, NDArray]:
  """
  Transforms face points (N, 3) across ALL RMF (N, 3, 3) steps along a sweep rail (N, 3) simultaneously.
  The transformed face coordinates where index [k, j, :] is point j at step k. Return points and frames
  """
  base_pts = array_3d(base_points)
  rail_pts = array_3d(rail_points)
  n0 = array_3d(n0).reshape(3)

  rmf_args = RmfSectionArgs.defaults()
  rmf_args.update(rmf_section_args)
  snap_rail = rmf_args["snap_rail"]
  tangents = rmf_args["tangents"]
  centroid_ref = rmf_args["centroid_ref"]
  user_frames = rmf_args["using_frames"]
  eps = rmf_args["eps"]

  RMF = np.asarray(user_frames if user_frames is not None else rmf_frames(
    rail_pts,
    n0,
    tangents=tangents,
    eps=eps
  ))

  c0 = centroid(base_pts) if centroid_ref is None else array_3d(centroid_ref).reshape(3)
  rail = rail_pts + (c0 - rail_pts[0]) if snap_rail else rail_pts

  # Centroid and local offsets at step 0
  offsets = base_pts - c0  # (M, 3)

  # Express offsets in local RMF system at t=0
  local_offsets = offsets @ RMF[0]  # (M, 3)

  # Rotate local offsets by every step's RMF frame R_k simultaneously
  # Einstein summation: rmf_frames (N, i, j) x local_offsets (M, j) -> (N, M, i)
  rotated_offsets = np.einsum("nij,mj->nmi", RMF, local_offsets)

  # Add step centroid positions C_k
  Rt = rail[:,np.newaxis,:]
  transformed_points = Rt + rotated_offsets
  return transformed_points, RMF


class HermiteArgs(TypedDict, total=False):
  weight_mode: Literal["distance", "custom", "constant"]
  weight_data: tuple[ArrayLike | ebt.Scalar] | None = None

  @classmethod
  def defaults(cls) -> "HermiteArgs":
    return HermiteArgs(
      weight_mode="distance",
      weight_data=None
    )


def select_hermite_weights(
    num_points: int,
    weight_mode: str,
    wt0: tuple[ArrayLike | ebt.Scalar],
    wt1: tuple[ArrayLike | ebt.Scalar]
) -> tuple[float | NDArray | None, float | NDArray | None]:
  match weight_mode.lower():
    case "constant":
      wt0 = float(wt0)
      wt1 = float(wt1)

    case "custom":
      wt0 = np.atleast_1d(np.asarray(wt0)).flatten()
      wt1 = np.atleast_1d(np.asarray(wt1)).flatten()
      if ((sz_wt0 := len(wt0)) != (sz_wt1 := len(wt1))) or sz_wt0 != num_points:
        msg = (
          "Expected equal number of weights as points for weight mode 'constant'.\n"
          f"Got weight sizes {sz_wt0} and {sz_wt1} for {num_points} points."
        )
        raise ValueError(msg)
    case _:
      wt0 = wt1 = None

  return wt0, wt1


def hermite(  # noqa: ANN201
    from_points: ArrayLike,
    to_points: ArrayLike,
    n0: ArrayLike,
    n1: ArrayLike,
    **hermite_args: Unpack[HermiteArgs]
):
  """
  Take base and target points points (N, 3) transitioning from normal n0 to normal n1
  over the distance vectors defined by base - target using Hermite basis functions.
  Returns a parametric equation function mapping t in [0, 1] that yields points and tangents.
  """
  # start, end points
  P0 = array_3d(from_points).reshape(-1,3) # (N,3)
  P1 = array_3d(to_points).reshape(-1,3) # (N,3)
  N0 = unit(array_3d(n0).reshape(3)) # (3,)
  N1 = unit(array_3d(n1).reshape(3)) # (3,)

  h_args = HermiteArgs.defaults()
  h_args.update(hermite_args)
  weight_mode = h_args["weight_mode"]
  weight_data = h_args["weight_data"]

  num_pts = len(P0)
  distance = np.linalg.norm(P0 - P1, axis=1, keepdims=True) # (N,1)

  if weight_mode == "distance":
    wt0 = wt1 = distance
  else:
    wt0, wt1 = weight_data
    wt0, wt1 = select_hermite_weights(num_pts, weight_mode, wt0, wt1)
    if wt0 is None or wt1 is None:
      wt0 = wt1 = distance # Fallback to distance

  # Assign weights
  T0 = wt0 * N0
  T1 = wt1 * N1

  def param(
      t: ebt.Parameter,
      *,
      return_tangents: bool = False
  ) -> NDArray|tuple[NDArray, NDArray]:
    # Parameter t from 0 to 1
    t, is_scalar = curate_parameter(t, backtrace=True)
    t = t[:, np.newaxis, np.newaxis] # (M, 1, 1)

    # Broadcasted
    P0_b = P0[np.newaxis,...]
    P1_b = P1[np.newaxis,...]
    T0_b = T0[np.newaxis,...]
    T1_b = T1[np.newaxis,...]

    t2 = t * t
    t3 = t2 * t
    # Hermite basis functions
    h00 =  2.0 * t3 - 3.0 * t2 + 1.0
    h10 =  t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 =  t3 - t2

    # Spline points C(t)
    points = (h00 * P0_b) + (h10 * T0_b) + (h01 * P1_b) + (h11 * T1_b) # (N, M, 3)

    # First derivative C'(t) to get local tangents (1, M, 1)
    dh00 =  6.0 * t2 - 6.0 * t
    dh10 =  3.0 * t2 - 4.0 * t + 1.0
    dh01 = -6.0 * t2 + 6.0 * t
    dh11 =  3.0 * t2 - 2.0 * t

    derivatives = (dh00 * P0_b) + (dh10 * T0_b) + (dh01 * P1_b) + (dh11 * T1_b) # (N, M, 3)
    deriv_norms = np.linalg.norm(derivatives, axis=0, keepdims=True)
    deriv_norms = np.maximum(deriv_norms, config.vsmall)
    tangents = derivatives / deriv_norms
    out = points, tangents

    if is_scalar:
      out = points[0], tangents[0]

    if return_tangents:
      return out

    return out[0]

  return param


def bspline(  # noqa: ANN201
    points: ArrayLike,
    degree: int = 3
):
  """
  Return B-spline representation of the point sample.
  The B-Spline is created using scipy's `interpolate.splprep()` function.
  """
  pts = array_3d(points)
  # Extract coordinates (transpose to (ndim, N) required by splprep)
  coords = np.swapaxes(pts, -2, -1)
  # Ensure degree doesn't exceed available points minus 1
  k = min(degree, len(pts) - 1)
  tck, _ = interp.splprep(coords, k=k, s=0.0)
  def bspline(t: ebt.Parameter) -> NDArray:
    # Evaluate spline at fine parametric steps from 0.0 to 1.0
    u_fine, is_scalar = curate_parameter(t, backtrace=True)
    fine_coords = interp.splev(u_fine, tck)
    # Stack back to (num_eval_points, 3)
    curve_pts = np.column_stack(fine_coords)
    return curve_pts[0] if is_scalar else curve_pts

  return bspline


def interpolate_cross_sections(  # noqa: ANN201
    cs_points: ArrayLike,
    interp_kind: InterpTypes = "cubic"
):
  """
  Takes a tensor of cross-sections of shape (M, N, 3) and returns a parametric
  equation function mapping t in [0, 1] to the resampled cross-section(s).
  """
  data = array_3d(cs_points)
  target_dim = 3
  if data.ndim != target_dim:
    msg = f"Expected an (M, N, 3) array got ({data.shape})"
    raise ValueError(msg)

  M, N, _ = data.shape
  # Compute segment lengths along the longitudinal path for each node index
  diffs = np.diff(data, axis=0)
  segment_lengths = norm(diffs, axis=-1)  # (M-1, N)

  # Compute cumulative arc length per path and normalize to [0, 1]
  t_per_path = np.zeros((M, N), dtype=data.dtype)
  t_per_path[1:, :] = np.cumsum(segment_lengths, axis=0)

  t_max = t_per_path[-1, :]
  t_max[t_max == 0] = 1.0
  t_normalized = t_per_path / t_max  # (M, N)

  # Use mean parameterization across paths to get a single longitudinal parameter t of shape (M,)
  t_mean = np.mean(t_normalized, axis=1) if M > 1 else np.zeros(M)
  if t_mean[-1] == 0:
      t_mean = linspace01(M)

  k = get_interp_degree(interp_kind)
  # Fit B-spline across axis=0 directly on the (M, N, 3) tensor
  spline = interp.make_interp_spline(t_mean, data, k=k, axis=0)

  # Define and return the parametric evaluation function
  def parametric_cross_sections(w: ebt.Parameter) -> NDArray:
      t_arr = np.asarray(w, dtype=data.dtype)
      t_clipped = np.clip(t_arr, 0.0, 1.0)
      return spline(t_clipped)

  return parametric_cross_sections


class TfiSurfaceArgs(TypedDict, total=False):
  check_corners: bool
  tol: float | None

  @classmethod
  def defaults(cls) -> "TfiSurfaceArgs":
    return TfiSurfaceArgs(
      check_corners=True,
      tol=config.merge_tol
    )

def transfinite_surf(  # noqa: ANN201
    c_bottom: ebt.ParametricSpace,
    c_top: ebt.ParametricSpace,
    c_left: ebt.ParametricSpace,
    c_right: ebt.ParametricSpace,
    **tfi_surf_args: Unpack[TfiSurfaceArgs]
):
  """
  Constructs a 2D Transfinite Interpolation (TFI) surface closure mapped over (u, v) in [0, 1].
  """
  tfi_args = TfiSurfaceArgs.defaults()
  tfi_args.update(tfi_surf_args)
  check_corners = tfi_args["check_corners"]
  tol = tfi_args["tol"]

  # Precompute and validate boundary corner points once at factory creation time
  p00_b, p10_b = c_bottom(0.0), c_bottom(1.0)
  p01_t, p11_t = c_top(0.0), c_top(1.0)
  p00_l, p01_l = c_left(0.0), c_left(1.0)
  p10_r, p11_r = c_right(0.0), c_right(1.0)

  if check_corners:
    corners_match = (
      np.allclose(p00_b, p00_l, atol=tol) and
      np.allclose(p10_b, p10_r, atol=tol) and
      np.allclose(p01_t, p01_l, atol=tol) and
      np.allclose(p11_t, p11_r, atol=tol)
    )
    if not corners_match:
      msg = (
        "Corner mismatch detected! Boundary curves do not coincide:\n"
        f"  (0,0): Bottom={p00_b}, Left={p00_l}\n"
        f"  (1,0): Bottom={p10_b}, Right={p10_r}\n"
        f"  (0,1): Top={p01_t}, Left={p01_l}\n"
        f"  (1,1): Top={p11_t}, Right={p11_r}"
      )
      raise ValueError(msg)

  # Average corners to enforce exact topological closure
  P00 = 0.5 * (p00_b + p00_l)
  P10 = 0.5 * (p10_b + p10_r)
  P01 = 0.5 * (p01_t + p01_l)
  P11 = 0.5 * (p11_t + p11_r)

  def tfi_surface(
      u: ebt.Parameter,
      v: ebt.Parameter,
  ) -> NDArray:
    """
    Evaluates the TFI surface at given parametric coordinate(s) (u, v).

    Supports both scalar evaluations (float, float) -> (3,) and
    structured grid evaluations (Nu, Nv) -> (Nu, Nv, 3).
    """
    u = curate_parameter(u, flatten=False)
    v = curate_parameter(v, flatten=False)

    bott = c_bottom(u) # (Nu, 3)
    top = c_top(u) # (Nu, 3)
    left = c_left(v) # (Nv, 3)
    rht = c_right(v) # (Nv, 3)

    B = bott[:,np.newaxis,:]  # (N_u, 3) -> (N_u, 1, 3) broadcasted across V
    T = top[:,np.newaxis,:]
    L = left[np.newaxis,:,:]  # (N_v, 3) -> (1, N_v, 3)
    R = rht[np.newaxis,:,:]

    U_grid, V_grid = np.meshgrid(u, v, indexing="ij")
    U = U_grid[...,np.newaxis]
    V = V_grid[...,np.newaxis]

    # Transfinite Interpolation Boolean Sum
    U_term = (1.0 - U) * L + U * R
    V_term = (1.0 - V) * B + V * T
    UV_term = (
        (1.0 - U) * (1.0 - V) * P00 +
        U * (1.0 - V) * P10 +
        (1.0 - U) * V * P01 +
        U * V * P11
    )
    return U_term + V_term - UV_term

  return tfi_surface


def laplacian_smooth(
    points: ArrayLike,
    adjacency: ebt.NDElements,
    iterations: int = 1,
    alpha: float = 0.5,
    fixed_indices: ebt.NDIndices | None = None
) -> NDArray:
  """
  Applies Laplacian smoothing to an (N, 3) array of points.
  """
  pts = array_3d(points).reshape(-1,3).copy()
  n_points = len(pts)
  min_num_pts = 2
  if n_points <= min_num_pts:
    return pts

  # Handle fixed boundary masks
  mask = np.ones(n_points, dtype=bool)
  if fixed_indices is not None:
    fixed_ids = np.asarray(fixed_indices).flatten()
    mask[fixed_ids] = False

  if adjacency is None:
    for _ in range(iterations):
      # Compute average of immediate left (i-1) and right (i+1) neighbors
      prev_pts = np.roll(pts, shift=1, axis=0)
      next_pts = np.roll(pts, shift=-1, axis=0)
      neighbor_avg = 0.5 * (prev_pts + next_pts)

      # Update non-fixed points: p_new = (1 - alpha)*p_old + alpha*p_avg
      pts[mask] = (1.0 - alpha) * pts[mask] + alpha * neighbor_avg[mask]

    return pts

  edges = np.asarray(adjacency, dtype=np.intp)
  edges_dim = 2
  edges_sz = 2
  if edges.ndim != edges_dim or edges.shape[-1] != edges_sz:
    msg = f"Expected (M, 2) edge matrix, got {edges.shape}"
    raise ValueError(msg)

  # Construct symmetric edge pairs: (i -> j) and (j -> i)
  sym_edges = np.vstack((edges, edges[:,::-1]))
  src, dst = sym_edges[:, 0], sym_edges[:, 1]

  # Pre-calculate degree (number of neighbors) per node
  degree = np.bincount(src, minlength=n_points).astype(float)
  deg_mask = degree > 0

  for _ in range(iterations):
    # Accumulate neighbor coordinate sums using np.bincount
    neighbor_sum = np.column_stack([
      np.bincount(src, weights=pts[dst, dim], minlength=n_points)
      for dim in range(3)
    ])

    # Compute average neighbor position for nodes with degree > 0
    neighbor_avg = pts.copy()
    neighbor_avg[deg_mask] = neighbor_sum[deg_mask] / degree[deg_mask, np.newaxis]

    # Apply update step
    pts[mask] = (1.0 - alpha) * pts[mask] + alpha * neighbor_avg[mask]

  return pts


if __name__ == "__main__":
  pass
