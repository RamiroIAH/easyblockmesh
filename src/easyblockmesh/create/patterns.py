"""
Pattern geometry objects across space.
"""
import numpy as np
from numpy.typing import ArrayLike

import easyblockmesh.core.geometry as geom
import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.ebtyping.ebtypes import to_operation


def circular_pattern[T: geom.GeometryMixin](
    data: T,
    axis: ArrayLike,
    origin: ArrayLike,
    n: int = 3,
    *,
    max_deg: ebt.Scalar = 360.0
) -> list[T]:
  """
  Creates a circular pattern of n rotated duplicates around a 3D axis and origin.
  """
  min_number = 1
  num = int(n)
  if num < min_number:
    msg = f"Number of pattern items n must be >= 1, got {n}."
    raise ValueError(msg)

  ax = f.unit(f.array_3d(axis).reshape(3), check_norm=True)
  orig = f.array_3d(origin).reshape(3)

  # Full circle (360 deg) excludes endpoint so index 0 and index (n-1) don't overlap
  max_theta = float(max_deg)
  is_full_circle = f.near_value(abs(max_theta), 360.0)
  theta = np.linspace(0.0, max_theta, num, endpoint=not is_full_circle)
  rotated = []
  for t in theta:
    cpy = data.copy()
    rotated.append(cpy.rotate(t, ax, orig))

  return rotated


def rectangular_pattern[T: geom.GeometryMixin](
    data: T,
    count_u: int,
    count_v: int,
    spacing_u: ebt.Scalar,
    spacing_v: ebt.Scalar,
    *,
    dir_u: ArrayLike | None = None,
    dir_v: ArrayLike | None = None,
) -> list[T]:
    """
    Creates a 2D grid/rectangular pattern. By default the X and Y unit vectors are used as the U and V directions.
    """
    cnt_u = int(count_u)
    cnt_v = int(count_v)
    min_count = 1
    if cnt_u < min_count or cnt_v < min_count:
      msg = f"Pattern counts must be at least 1. (got count_u = {cnt_u}, count_v = {cnt_v})"
      raise ValueError(msg)

    if dir_u is None:
      dir_u = f.I_HAT

    if dir_v is None:
      dir_v = f.J_HAT

    # Ensure positive distances
    spac_u = abs(float(spacing_u))
    spac_v = abs(float(spacing_v))

    ud = f.unit(f.array_3d(dir_u).reshape(3), check_norm=True)
    vd = f.unit(f.array_3d(dir_v).reshape(3), check_norm=True)

    # Precompute all translation vectors T(i, j) shape (count_u, count_v, 3)
    i_indices = np.arange(cnt_u)
    j_indices = np.arange(cnt_v)

    # Grid offset generation via broadcasting
    translations = (
      i_indices[:, None, None] * spac_u * ud +
      j_indices[None, :, None] * spac_v * vd
    )  # Shape: (count_u, count_v, 3)

    # Generate patterned instances
    patterned_items = []
    # Flatten translation loop for clean generation
    for t_vec in translations.reshape(-1, 3):
      # Skip translation for origin copy (i=0, j=0)
      flat_vec = t_vec.reshape(3)
      if f.near_zero(f.norm(flat_vec)):
        patterned_items.append(data.copy())
        continue

      # Translate geometry
      new_item = data.copy().translate(flat_vec)
      patterned_items.append(new_item)

    return patterned_items

#------------------------------*
# Operation
#------------------------------*

RectangularPatternOp = to_operation(rectangular_pattern)
CircularPatternOp = to_operation(circular_pattern)

if __name__ == "__main__":
  pass
