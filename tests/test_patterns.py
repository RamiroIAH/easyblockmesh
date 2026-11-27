import numpy as np

import easyblockmesh as eb
import easyblockmesh.util.mathfuncs as f
from easyblockmesh.create.patterns import circular_pattern, rectangular_pattern

UNIT_QUAD = f.array_3d([
  [0,0,0],
  [1,0,0],
  [1,1,0],
  [0,1,0]
], eb.config.dtype_float)

UNIT_CUBE = np.vstack((UNIT_QUAD, UNIT_QUAD + f.K_HAT))

FILE_PATH = r"./tests/testCase/system/blockMeshDict"


def build_cube():
  cube = eb.block(UNIT_CUBE)
  cube.top.set_patch_name("top")
  cube.bottom.set_patch_name("bottom")
  cube.bottom.grade_path("front", 10)
  cube.bottom.grade_path("left", 10)
  cube.define_grading(10)
  return cube


def test_rect_pattern():
  spac_u = spac_v = 2.0
  Nu = Nv = 5
  cube = build_cube()
  patterned = rectangular_pattern(
    cube,
    Nu,
    Nv,
    spac_u,
    spac_v
  )

  mesh = eb.MeshEditor()
  mesh.add(*patterned)
  mesh.write(FILE_PATH, version="v2606")


def test_circ_pattern():
  cube = build_cube()
  orig = cube.bottom.centroid()
  cube.translate(5.0 * f.K_HAT)

  ax = f.I_HAT
  num = 10

  patterned = circular_pattern(
    cube,
    ax,
    orig,
    num
  )

  mesh = eb.MeshEditor()
  mesh.add(*patterned)
  # mesh.write(FILE_PATH, version="v2606")
