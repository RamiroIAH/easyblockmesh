from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Unpack

import numpy as np

import easyblockmesh.ebtyping.exceptions as ebe
import easyblockmesh.foam.blockmeshutil as meshutil
import easyblockmesh.foam.foamdata as fd
import easyblockmesh.foam.formatters as ffmt
from easyblockmesh.util import indexers

GradingMethods = Literal["simple", "edge"]

def write_block_mesh( # noqa: C901, PLR0912, PLR0915 TODO @RamiroIAH: Break up this function for future maintenance
    filepath: Path,
    block_data: fd.BlockData,
    boundary_patches: Sequence[meshutil.FoamDict] | None = None,
    geometry: Sequence[meshutil.FoamDict] | None = None,
    default_patch: meshutil.FoamDict | None = None,
    grading_method: GradingMethods = "simple",
    scale: float = 1.0,
    **version_args: Unpack[meshutil.VersionArgs]
) -> None:
  """Write the blockMeshDict at the target file path."""

  nl = "\n"
  nl2 = nl * 2
  blocks_store = []
  edge_store = []

  boundary_patches = list(boundary_patches or [])
  geometry = list(geometry or [])

  # Build hex element mask
  hex_elements = block_data.hex_connect

  # Edge and grading control
  grading_database = block_data.grading_database
  edge_database = block_data.edge_database
  edge_control = set() # Avoid handling already written edges

  # Zone data
  cell_zones = block_data.cell_zones
  zone_tags = block_data.zone_tags
  write_zones = len(cell_zones) > 0

  for block_index, raw_block_ids in enumerate(hex_elements):
    block_label_comment = f"// Block {block_index}"
    is_masked = block_data.masked_blocks[block_index] == 1
    if is_masked:
      continue

    block_ids = raw_block_ids
    block_tag = block_data.block_2_tracer[block_index]
    geom_tracer = block_data.geom_tracers[block_tag]
    stack_name, plane1, plane2 = geom_tracer

    # Initialize tracking sets and storage lists
    # Grading can vary from a set of 3 items for simple grading
    # or 12 items for edge grading
    block_edges_list = []
    method = grading_method.lower()
    if method == "edge":
      ax_str = "grading edges"
      required_grading = set(indexers.EDGE_TO_AXIS_MAP.keys())  # {0, 1, ..., 11}
      block_grading_list = [None] * 12
    elif method == "simple":
      ax_str = "grading axes"
      required_grading = set(indexers.AXIS_TO_EDGE_MAP.keys())  # {0, 1, 2}
      block_grading_list = [None] * 3
    else:
      msg = f"Unknown grading method {grading_method}, please select 'simple' or 'edge'."
      raise ValueError(msg)

    # Splitting is fixed at 3 items
    required_splitting = set(indexers.AXIS_TO_EDGE_MAP.keys())  # {0, 1, 2}
    block_splitting_list = [None] * 3

    # Write block edges and grading
    for edge_index, (start, end) in enumerate(indexers.EDGE_SET):

      # Get key according to unmapped connectivity
      wire = raw_block_ids[[start, end]]
      key = (min(wire), max(wire))
      bundle = grading_database.get(key)
      edge = edge_database.get(key)

      # Search for edge, if found append it to the store
      if edge is not None:
        # Write this block's found edges
        write_criteria = (
          edge.has_points() and not edge.instruction.is_collapsed(),
          edge.projections.has_geometries(),
        )
        if any(write_criteria):
          remapped_wire = block_ids[start], block_ids[end]
          canonical_wire = min(remapped_wire), max(remapped_wire)
          if canonical_wire not in edge_control:
            edge_comment_str = f"edge index {edge_index}"
            edge_str = edge.foam_repr(wire_override=remapped_wire)
            block_edges_list.append(block_label_comment + " : " + edge_comment_str + nl + edge_str)
            edge_control.add(canonical_wire)

      # Write block grading descriptors
      if bundle is None:
        continue

      split_count, grading = bundle.split_count, bundle.expansion
      working_ax = indexers.EDGE_TO_AXIS_MAP[edge_index]
      grading_index = edge_index if method == "edge" else working_ax

      # Check if this edge can supply missing data
      grading_undefined = grading_index in required_grading
      splitting_undefined = working_ax in required_splitting

      # Update grading tracking
      if grading_undefined:
        required_grading.remove(grading_index)
        block_grading_list[grading_index] = grading

      # Update splitting tracking
      if splitting_undefined:
        required_splitting.remove(working_ax)
        block_splitting_list[working_ax] = split_count

    # Validate complete definition
    if len(required_grading) > 0 or len(required_splitting) > 0:
      grading_err = f"missing {ax_str}: {sorted(required_grading)}" if required_grading else ""
      split_err = f"missing splitting axes: {sorted(required_splitting)}" if required_splitting else ""
      msg = (
        f"Encountered partially defined block from stack: '{stack_name}' with face planes:",
        f"Bottom plane: '{plane1}'",
        f"Top plane: '{plane2}'",
        f"Cannot set grading data for block {block_index}:\n  {split_err}\n  {grading_err}"
      )
      raise ebe.UndefinedGradingError("\n".join(msg))

    # Get zone name
    zone_name = None
    if write_zones:
      zone_index = zone_tags[block_index]
      if zone_index >= 0:
        zone_name = cell_zones[zone_tags[block_index]]


    print(f"Adding block {block_index}" + (f" with cell zone '{zone_name}'" if zone_name else ""))
    tracer_str = f"(stack: {stack_name}, plane_1: {plane1}, plane_2: {plane2})"
    blocks_store.append(block_label_comment + " " + tracer_str)
    block_str = meshutil.format_block(block_ids, block_splitting_list, block_grading_list, zone_name)
    blocks_store.append(block_str)

    # Add edges if any
    if block_edges_list:
      edge_store.extend(block_edges_list)

  # Handle projections
  project_nodes = np.any(block_data.projected_nodes >= 0)
  project_faces = np.any(block_data.projected_faces >= 0)
  labels = block_data.projection_labels
  vertex_store = []
  if project_nodes:
    for i, label_tag in enumerate(block_data.projected_nodes):
      point_str = ffmt.foam_vector(block_data.points[i], n_indent=0)
      if label_tag >= 0:
        label = labels[int(label_tag)]
        vertex_store.append(label.foam_repr(point_str))
        continue
      vertex_store.append(point_str)

  face_store = []
  if project_faces:
    hex_faces = np.sort(hex_elements[~block_data.masked_blocks][...,indexers.FACE_SET])
    faces = hex_faces.reshape(-1,4)
    face_tags = block_data.projected_faces
    mask = face_tags >= 0
    projected_faces = faces[mask]
    for face, label_tag in zip(projected_faces, block_data.projected_faces[mask], strict=True):
      label = labels[int(label_tag)]
      face_str = ffmt.foam_vector(face, n_indent=0)
      face_store.append(label.foam_repr(face_str, is_face=True))

  # Handle boundary patches
  boundary_list: list[meshutil.FoamDict] = []
  patch_set = {patch.name:patch for patch in boundary_patches if patch.name is not None}
  for patch_label, patch_faces in block_data.boundary_faces.items():
    patch = patch_set.get(patch_label, meshutil.FoamDict(name=patch_label))
    patch.set_entries(type=patch.entries.get("type", "patch"))
    patch.set_entries(faces=ffmt.foam_vector(patch_faces))
    boundary_list.append(patch)
    print(f"Adding boundary patch '{patch.name}' with type '{patch.entries["type"]}'")

  # Proceed to write file
  with Path(filepath).open("w") as meshfile:
    print("Writing blockMeshDict at " + str(filepath))
    # Header and convert to meters
    meshfile.write(meshutil.format_foam_header(**version_args))
    meshfile.write(nl2)
    meshfile.write(meshutil.format_convert_to_meters(float(scale), **version_args))
    meshfile.write(nl2)

    # Searchable geometry
    if len(geometry) > 0:
      body = nl2.join(g.foam_repr() for g in geometry)
      meshfile.write("geometry {\n" + ffmt.indent(body, 1) + "\n" + "}")
      meshfile.write(nl2)

    # Vertices
    if vertex_store:
      meshfile.write(f"vertices {ffmt.foam_list(vertex_store, sep=nl)}")
    else:
      meshfile.write(f"vertices {ffmt.foam_vector(block_data.points, end_semicolon=True)}")
    meshfile.write(nl2)

    # Blocks
    meshfile.write(f"blocks {ffmt.foam_list(blocks_store, sep=nl)}")
    meshfile.write(nl2)

    # Edges
    meshfile.write(f"edges {ffmt.foam_list(edge_store, sep=nl)}")
    meshfile.write(nl2)

    # Faces
    if face_store:
      meshfile.write(f"faces {ffmt.foam_list(face_store, sep=nl)}")
      meshfile.write(nl2)

    # Boundary
    if default_patch is not None:
      meshfile.write(default_patch.foam_repr())

    meshfile.write(f"boundary {ffmt.foam_list(boundary_list, sep=nl2, end_semicolon=True, formatter=repr)}")
    meshfile.write(nl2)
    meshfile.write(meshutil.library_footer())
    print("Done!")


if __name__ == "__main__":
  pass
