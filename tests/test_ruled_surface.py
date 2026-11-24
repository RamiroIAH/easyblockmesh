import numpy as np

import easyblockmesh as eb
import easyblockmesh.util.mathfuncs as f


def test_ruled_surface():

  x = [0, 1, 2, 3]
  y = [0, 0, 0, 0]
  z = [0, 0, 0, 0]

  translation = (0, 1, 0)
  side_front = np.column_stack((x, y, z))
  side_back = eb.translate(side_front, translation)
  side_left = np.vstack((side_front[0], side_back[0]))
  side_right = np.vstack((side_front[-1], side_back[-1]))

  St = f.transfinite_surf(
    f.parametrize_curve(side_front),
    f.parametrize_curve(side_back),
    f.parametrize_curve(side_left),
    f.parametrize_curve(side_right),
    tol=eb.config.merge_tol
  )

  U = f.linspace01(4) # Front and back
  V = f.linspace01(2) # Left and right

  front = eb.CurveChain(points=side_front, elems=[None, eb.OriginArc((1.5,-1, 0)), None])
  back = front.copy().translate(translation)
  left = eb.CurveChain(points=[front.points[0], back.points[0]])
  right = eb.CurveChain(points=[front.points[-1], back.points[-1]])

  front_pts = St(U, [0]).reshape(-1, 3)
  back_pts = St(U, [1]).reshape(-1, 3)
  left_pts = St([0], V).reshape(-1, 3)
  right_pts = St([1], V).reshape(-1, 3)

  np.testing.assert_allclose(front.points, front_pts, atol=eb.config.vsmall)
  np.testing.assert_allclose(back.points, back_pts, atol=eb.config.vsmall)
  np.testing.assert_allclose(left.points, left_pts, atol=eb.config.vsmall)
  np.testing.assert_allclose(right.points, right_pts, atol=eb.config.vsmall)

  # Attempt to build a curve chain grid
  eb.curve_chain_grid(front, back, left, right)
