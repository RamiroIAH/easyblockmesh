import numpy as np

import easyblockmesh as eb
import easyblockmesh.util.mathfuncs as f

UNIT_QUAD = f.array_3d([
    [0,0,0],
    [1,0,0],
    [1,1,0],
    [0,1,0]
], eb.config.dtype_float)


def test_unit_quad_multi_extrude():
  num = 10
  f1 = eb.face(UNIT_QUAD)
  f_target = eb.translate(UNIT_QUAD, f.K_HAT * num)
  for _ in range(num):
    b1 = eb.extrude(f1, distance=1.0)
    f1 = b1.top

  np.testing.assert_allclose(b1.top.points, f_target, atol=eb.config.vsmall)


def test_unit_quad_multi_revolve():
  num = 10
  full_angle = 90
  part_angle = full_angle / num
  ax = f.I_HAT
  orig = f.I_HAT * 0.5
  f1 = eb.face(UNIT_QUAD)
  f_target = eb.rotate(UNIT_QUAD, full_angle, ax, orig)
  for _ in range(num):
    r1 = eb.revolve(f1, part_angle, ax, orig)
    f1 = r1.top

  np.testing.assert_allclose(r1.top.points, f_target, atol=eb.config.vsmall)


def test_unit_quad_sduct():
  duct_start = f.ZERO_VECTOR
  duct_end = 10 * f.K_HAT + 2.5 * f.J_HAT
  w1 = 25
  w2 = 25
  num_rail_pts = 50
  N0 = f.K_HAT * w1
  N1 = f.K_HAT * w2

  f1 = eb.face(UNIT_QUAD)
  Pt = f.hermite(
    duct_start,
    duct_end,
    N0,
    N1,
    weight_mode="constant",
    weight_data=(w1, w2)
  )
  duct_rail = Pt(f.linspace01(num_rail_pts)).reshape(-1,3) + f1.centroid()
  duct = eb.sweep(f1, duct_rail)

  np.testing.assert_allclose(duct.top.centroid(), duct_rail[-1], atol=eb.config.vsmall)
  np.testing.assert_allclose(duct.top.normal(), f.K_HAT, atol=eb.config.vsmall)


def test_unit_quad_loft():
  base = eb.face(UNIT_QUAD)
  base.grade_path("front", split_count=10)
  base.grade_path("left", split_count=10)
  rev = eb.revolve(base, 90, f.I_HAT, -f.J_HAT)
  transcaled = rev.top.copy().translate(rev.top.normal() * 5.0).iso_scale(2.0)
  loft = eb.loft(rev.top, transcaled, rho=f.linspace01(50))
  rev.define_grading(split_count=30)
  loft.define_grading(split_count=30)

  assert loft.cross_sections.num_sections == 50
