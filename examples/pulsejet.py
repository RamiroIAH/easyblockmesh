"""
A valve-less pulse jet geometry.
"""  # noqa: INP001
from itertools import pairwise

import numpy as np

import easyblockmesh as eb
import easyblockmesh.util.mathfuncs as f


def main() -> None:

  file = r"exampleCase/system/blockMeshDict"

  mesh = eb.MeshEditor() # Create a mesh editor to add mesh components and metadata objects.

  # Unitless dimensions

  cell_size_z = 0.05
  inlet_radius = 0.25
  outlet_radius = 0.4
  chamber_radius = 0.35

  inner_radius_frac = 0.7 # 70% of outer radius

  inlet_tube_length = inlet_radius * 5
  chamber_cone_length = chamber_radius
  chamber_length = inlet_tube_length * 0.8
  chamber_to_elbow_length = inlet_tube_length * 0.7

  chamber_pipe_positions_z = np.cumsum(
    [
      0,
      inlet_tube_length,
      chamber_cone_length,
      chamber_length,
      chamber_cone_length,
      chamber_to_elbow_length
    ]
  )

  chamber_pipe_radiuses = [
    inlet_radius,
    inlet_radius,
    chamber_radius,
    chamber_radius,
    inlet_radius,
    inlet_radius
  ]

  labels = [
    "inlet_pipe",
    "bottom_cone",
    "chamber",
    "top_cone",
    "chamber_to_elbow"
  ]

  def chamber_pipe_cross_section(z: float, radius: float) -> eb.FacePlane:
    sect = eb.ogrid_four_core(radius, radius * inner_radius_frac)
    sect.translate(z * sect.normal())
    return sect

  def loft_pipe(p0: eb.FacePlane, p1: eb.FacePlane) -> eb.FaceStack:
    return eb.loft(p0, p1, add_cross_sections=False)

  # For each z-coordinate pair, create a loft and define grading
  chamber_pipe: list[eb.FaceStack] = []
  for (z1, z2), (r1, r2), label in zip(pairwise(chamber_pipe_positions_z), pairwise(chamber_pipe_radiuses), labels, strict=True):
    p0 = chamber_pipe_cross_section(z1, r1)
    p1 = chamber_pipe_cross_section(z2, r2)
    pipe_loft = loft_pipe(p0, p1).set_label(label)
    pipe_loft.define_grading(int((z2 - z1) / cell_size_z))
    chamber_pipe.append(pipe_loft)

  lookup: dict[str, int] = dict(zip(labels, range(len(labels))))

  chamber_pipe_length = chamber_pipe_positions_z[-1]
  chamber_to_elbow_section = chamber_pipe[lookup["chamber_to_elbow"]].top.copy()
  pivot_radius = chamber_pipe_length / 4
  pivot_point = pivot_radius * f.I_HAT + chamber_to_elbow_section.centroid()

  def revolve90(sect: eb.FacePlane) -> eb.FaceStack:
    return eb.revolve(
      base=sect,
      angle_deg=90,
      axis=f.J_HAT,
      origin=pivot_point
    )

  elbow_length = np.pi * pivot_radius
  num_cells_elbow = elbow_length / cell_size_z

  # Rotate 180 degrees
  elbow1 =  revolve90(chamber_to_elbow_section)
  elbow2 = revolve90(elbow1.top)

  # Nozzle pipe
  outlet = elbow2.top.copy()
  outlet.translate(chamber_pipe_length * outlet.normal()).iso_scale(outlet_radius / inlet_radius)
  nozzle = eb.loft(elbow2.top, outlet, add_cross_sections=False)

  # Define section grading, will be propagated across the mesh
  inlet_pipe = chamber_pipe[lookup["inlet_pipe"]]
  inlet = inlet_pipe.bottom
  inlet.grade_path("r", 20, 0.1) # Reduce cell size on walls
  inlet.grade_path("theta", 10)

  # Define out-of-plane grading for elbows, one value is enough
  # since it will be propagated to adjacent edges
  elbow1.define_grading(int(num_cells_elbow / 2))
  elbow2.define_grading(int(num_cells_elbow / 2))

  # Define out-of-plane grading for nozzle
  nozzle.define_grading(int(chamber_pipe_length / cell_size_z))

  stacks = [*chamber_pipe, elbow1, elbow2, nozzle]

  inlet_pipe.bottom.set_patch_name("inlet")
  outlet.set_patch_name("outlet")
  mesh.add(*stacks)
  mesh.write(file, version="v2606")


if __name__ == "__main__":
  main()
