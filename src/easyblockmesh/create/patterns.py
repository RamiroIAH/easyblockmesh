import numpy as np
from numpy.typing import ArrayLike
from copy import deepcopy

from easyblockmesh.ebtyping.ebtypes import to_operation
import easyblockmesh.transform.transform3D as t3d
import easyblockmesh.util.mathfuncs as f
import easyblockmesh.core.geometry as geom
import easyblockmesh.ebtyping.ebtypes as ebt
from easyblockmesh.settings import config

def circular_pattern(
    data: geom.Geometry, 
    /, 
    axis: ArrayLike, 
    origin: ArrayLike,
    n: int = 3,
    *, 
    max_deg: ebt.Scalar= 360.0
) -> list[geom.Geometry]:
  """
  Creates a circular pattern of n rotated duplicates around a 3D axis and origin.
  """
  assert n >= 1, f"Number of pattern items n must be >= 1, got {n}."
  axis = f.unit(axis).reshape(3)
  origin = f.array_3d(origin).reshape(3)
  
  # Full circle (360 deg) excludes endpoint so index 0 and index (n-1) don't overlap
  is_full_circle = f.near_value(abs(max_deg), 360.0)
  theta = np.deg2rad(np.linspace(0.0, max_deg, n, endpoint=not is_full_circle))
  rotated = []
  for t in theta:
    rotated.append(t3d.rotate(data, t, axis, origin))

  return rotated

def rectangular_pattern(
    data: geom.Geometry,
    count_u: int,
    count_v: int,
    spacing_u: ebt.Scalar,
    spacing_v: ebt.Scalar,
    dir_u: ArrayLike=None,
    dir_v: ArrayLike=None,
) -> list[geom.Geometry]:
    """
    Creates a 2D grid/rectangular pattern of a FacePlane or FaceStack.

    Parameters:
        item: The base FacePlane or FaceStack to pattern.
        count_u: Number of instances along the primary u-axis (>= 1).
        count_v: Number of instances along the secondary v-axis (>= 1).
        spacing_u: Distance between copies along direction u.
        spacing_v: Distance between copies along direction v.
        dir_u: Optional 3D vector for u-direction.
        dir_v: Optional 3D vector for v-direction.

    Returns:
        pattern_grid: Flattened or structured list of transformed instances.
    """
    if count_u < 1 or count_v < 1: raise ValueError(f"Pattern counts must be at least 1. (got {count_u = }, {count_v = })")
    if dir_u is None: dir_u = (1,0,0)
    if dir_v is None: dir_v = (0,1,0)

    # Ensure positive distances
    spacing_u = abs(spacing_u)
    spacing_v = abs(spacing_v)

    dir_u = f.unit(f.array_3d(dir_u).reshape(3), check_norm=True)
    dir_v = f.unit(f.array_3d(dir_v).reshape(3), check_norm=True)

    # Precompute all translation vectors T(i, j) shape (count_u, count_v, 3)
    i_indices = np.arange(count_u)
    j_indices = np.arange(count_v)
    
    # Grid offset generation via broadcasting
    translations = (
      i_indices[:, None, None] * spacing_u * dir_u +
      j_indices[None, :, None] * spacing_v * dir_v
    )  # Shape: (count_u, count_v, 3)

    # Generate patterned instances
    patterned_items = []
    # Flatten translation loop for clean generation
    for t_vec in translations.reshape(-1, 3):
      # Skip translation for origin copy (i=0, j=0)
      if f.near_zero(t_vec):
        patterned_items.append(deepcopy(data))
        continue

      # Translate geometry
      dx, dy, dz = t_vec
      new_item =t3d.translate(data, dx, dy, dz)
      patterned_items.append(new_item)

    return patterned_items

#------------------------------*
# Operation
#------------------------------*

RectangularPatternOp = to_operation(rectangular_pattern)
CircularPatternOp = to_operation(circular_pattern)

if __name__ == '__main__':
  pass