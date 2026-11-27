import easyblockmesh as eb

FILE_PATH = r"./tests/testCase/system/blockMeshDict"

def build_pipe():
  radius_inner = 1.0
  radius_outer = 1.0 * 1.5
  pipe_length = 10.0

  pipe_bottom = eb.ogrid_four_core(radius_outer, radius_inner, arc_type="midpoint").set_label("pipe_bottom")
  print(pipe_bottom)
  pipe = eb.extrude(pipe_bottom, pipe_length).set_label("pipe")

  pipe.bottom.set_patch_name("inlet")
  pipe.top.set_patch_name("outlet")

  cell_z = 0.1
  pipe_bottom.grade_path("theta", split_count=10, expansion=1)
  pipe_bottom.grade_path("r", split_count=10, expansion=0.5) # Lower cell size at the walls
  pipe.define_grading(split_count=int(pipe_length / cell_z), expansion=1.0)
  return pipe


def test_write_qtz():
  mesh = eb.MeshEditor()
  pipe = build_pipe()
  mesh.add(pipe)
  mesh.merge_options.update(method="qtz")
  mesh.write(FILE_PATH, version="v2606")


def test_write_kdtree():
  mesh = eb.MeshEditor()
  pipe = build_pipe()
  mesh.add(pipe)
  mesh.merge_options.update(method="kdtree")
  mesh.write(FILE_PATH, version="v2606")
