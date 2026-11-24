import easyblockmesh as eb

FILE_PATH = r"./tests/testCase/system/blockMeshDict"

def test_write_pipe():
  radius_inner = 1.0
  radius_outer = 1.0 * 1.5
  pipe_length = 10.0

  mesh = eb.MeshEditor()

  pipe_bottom = eb.ogrid_four_core(radius_outer, radius_inner, arc_type="midpoint").set_label("pipe_bottom")
  print(pipe_bottom)
  pipe = eb.extrude(pipe_bottom, pipe_length).set_label("pipe")

  pipe.bottom.set_patch_name("inlet")
  pipe.top.set_patch_name("outlet")

  cell_z = 0.1
  pipe_bottom.grade_path("theta", split_count=10, expansion=1)
  pipe_bottom.grade_path("r", split_count=10, expansion=0.5) # Lower cell size at the walls
  pipe.define_grading(split_count=int(pipe_length / cell_z), expansion=1.0)

  mesh.add(pipe)
  mesh.write(FILE_PATH, version="v2606")


def test_write_pipe_projected():
  radius_inner = 1.0
  radius_outer = 1.0 * 1.5
  pipe_length = 10.0

  mesh = eb.MeshEditor()

  cyl1 = mesh.meta.add_searchable_geometry(
    "cyl1",
    "searchableCylinder",
    radius = radius_outer * 2.0,
    point1 = [0, 0, -20],
    point2 = [0, 0, 20]
  )


  pipe_bottom = eb.ogrid_four_core(radius_outer, radius_inner, arc_type="origin").set_label("pipe_bottom")
  print(pipe_bottom)
  pipe = eb.extrude(pipe_bottom, pipe_length).set_label("pipe")

  pipe.bottom.set_patch_name("inlet")
  pipe.top.set_patch_name("outlet")

  cell_z = 0.1
  pipe_bottom.grade_path("theta", split_count=10, expansion=1)
  pipe_bottom.grade_path("r", split_count=10, expansion=0.5) # Lower cell size at the walls
  pipe.define_grading(split_count=int(pipe_length / cell_z), expansion=1.0)

  # project walls
  pipe.project_boundary("outer_circ", cyl1.name)

  mesh.add(pipe)
  mesh.write(FILE_PATH, version="v2606")
