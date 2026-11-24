import numpy as np

import easyblockmesh as eb
import easyblockmesh.util.mathfuncs as f

UNIT_QUAD = f.array_3d([
    [0,0,0],
    [1,0,0],
    [1,1,0],
    [0,1,0]
], eb.config.dtype_float)

def test_unit_quad_unit_extrude():
  c1 = np.vstack((UNIT_QUAD, UNIT_QUAD + f.K_HAT))
  f1 = eb.face(UNIT_QUAD)
  b1 = eb.extrude(f1, distance=1.0)

  np.testing.assert_allclose(b1.points, c1, atol=eb.config.vsmall)




