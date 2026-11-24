from collections import deque
from collections.abc import Sequence
from itertools import count, zip_longest
from typing import Literal, TypedDict, Unpack

import numpy as np

import easyblockmesh.core.elements as elem
import easyblockmesh.core.geometry as geom
import easyblockmesh.core.lookup as lkp
import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.foam.foamdata as fd
from easyblockmesh.core import addressing
from easyblockmesh.create.facestack import FaceStack
from easyblockmesh.foam import edges, grading
from easyblockmesh.foam.blockmeshutil import ProjectToken
from easyblockmesh.settings import config
from easyblockmesh.util import indexers


def sync_grading_database(
    incoming_bundle: grading.GradingBundle,
    grading_database: fd.GradingDatabase
) -> ebt.Wire:
  """
  Add grading data to grading database using canonical vertex ordering.
  Guarantees 'keep=True' bundles are enforced and updates existing entries.
  """
  key = (-1,-1)
  ins = incoming_bundle.instruction
  if not ins.has_wire():
    return key

  key = ins.canonical_wire()
  incoming_wire = ins.wire
  keep_incoming = ins.keep
  # Handle Key Collision / Database Update
  if key in grading_database:
    found_bundle = grading_database[key]
    keep_found = found_bundle.instruction.keep
    found_wire = found_bundle.instruction.wire

    # Check if edge direction matches the registered connection direction
    incoming_g = incoming_bundle.expansion if found_wire == incoming_wire else incoming_bundle.expansion.inverse()
    incoming_s = incoming_bundle.split_count

    freeze_found = keep_found and not keep_incoming
    # If existing edge is frozen, do not allow grading override if contains propagation
    if freeze_found:
      return key

    # # Synchronize grading only
    found_bundle.split_count = incoming_s
    found_bundle.expansion = incoming_g

  # Handle new key insertion
  else:
    grading_database[key] = incoming_bundle

  return key


def propagate_grading(
    bundle: grading.GradingBundle,
    hex_connect: ebt.NDElements,
    grading_database: fd.GradingDatabase,
    propagation_set: fd.PropagationSet | None = None
) -> tuple[fd.GradingDatabase, fd.PropagationSet]:
  """
  Propagate grading data using global hex connectivity and a single grading bundle.
  The bundle must have a valid connect.
  """
  prop_set: fd.PropagationSet = propagation_set if propagation_set is not None else set()

  if not bundle.has_grading() or not bundle.has_splitting():
    return grading_database, prop_set

  if not bundle.instruction.has_wire():
    return grading_database, prop_set

  if not bundle.instruction.propagate:
    sync_grading_database(bundle, grading_database)
    return grading_database, prop_set

  # Build query and search databases
  hex_elements = elem.check_category(hex_connect, elem.HEX)
  raw_edge_wires = hex_elements[..., indexers.EDGE_SET]
  sorted_edge_wires = np.sort(raw_edge_wires, axis=-1)
  user_wire = np.atleast_2d(bundle.instruction.canonical_wire())

  # Get all elements where this edge is present, along with position in that element
  seed_search = elem.find_elements(
    user_wire,
    sorted_edge_wires,
    sort_queries=False,
    sort_db=False
  )

  # Cannot propagate with given info
  if seed_search.size == 0:
    return grading_database, prop_set

  # Kickstart the queue with the found elements from seed
  seed_wire_addr = tuple(tuple(addr) for addr in seed_search) # Initial found wires to propagate to
  queue: deque[ebt.WireAddress] = deque(seed_wire_addr) # Queue to store wavefront
  visited_block_edges: fd.PropagationSet = prop_set.union(seed_wire_addr) # Avoid repeated updates
  while queue:
    next_addr = queue.popleft()
    found_elem_id, found_edge_index = next_addr
    raw_element_wires = raw_edge_wires[found_elem_id]

    # 1) Get the axis from the edge index
    # 2) Get the edges on that axis
    found_ax = indexers.EDGE_TO_AXIS_MAP[found_edge_index] # 1)
    axis_positions = indexers.AXIS_TO_EDGE_MAP[found_ax]   # 2)

    # For every position on the axis, update the database using the position's wire
    for i in axis_positions:
      raw_found_wire = raw_element_wires[i]
      sorted_found_wire = np.sort(raw_found_wire)
      is_seed_wire = np.all(sorted_found_wire == user_wire) # Wire across whole mesh must remain freezed

      # Update propagation metadata
      bundle_candidate = bundle.copy()
      bundle_candidate.instruction.wire = tuple(raw_found_wire)
      bundle_candidate.instruction.keep = is_seed_wire

      # Sync database
      sync_grading_database(bundle_candidate, grading_database)

      # Append new searches to the queue
      prop_search = elem.find_elements(np.atleast_2d(sorted_found_wire), sorted_edge_wires, sort_queries=False, sort_db=False)
      if prop_search.size == 0:
        continue

      # Add additional blocks where this edge is present
      for prop_addr in prop_search:
        prop_tup = tuple(prop_addr)
        if prop_tup not in visited_block_edges:
          visited_block_edges.add(prop_tup)
          queue.append(prop_tup)

  return grading_database, prop_set


def sync_instruction(
    ins: addressing.WireInstruction,
    hex_layer: ebt.NDElements,
    mode: Literal["bottom", "top", "sides"],
):
  """
  Add a wire to the instruction.
  """
  if not ins.is_valid():
    return
  element_id = ins.element_id
  edge_index = ins.edge_index(mode)
  hex_element = hex_layer[element_id]
  start, end = indexers.EDGE_SET[int(edge_index)]
  raw_wire = tuple(hex_element[[start, end]])
  ins.wire = raw_wire


def sync_edge_database(
    edge: edges.Edge,
    edge_database: fd.EdgeDatabase
) -> ebt.Wire:
  """
  Add edge data to edge database using canonical vertex ordering.
  Guarantees 'keep=True' edges are enforced and updates existing entries.
  """
  key = (-1,-1)
  if not edge.instruction.has_wire() or edge.instruction.is_collapsed():
    return key

  key = edge.instruction.canonical_wire()
  if key in edge_database:
    found_edge = edge_database[key]
    found_keep_flag = found_edge.instruction.keep
    incoming_keep_flag = edge.instruction.keep
    keep_found = found_keep_flag and not incoming_keep_flag
    if not keep_found:
      edge_database[key] = edge
  else:
    edge_database[key] = edge
  return key


def sync_projections(
    stack: FaceStack,
    point_labels: ebt.NDIndices,
    node_proj_database: ebt.LabeledElements,
    wire_proj_database: ebt.LabeledElements,
    quad_proj_database: ebt.LabeledElements
) -> tuple[ebt.LabeledElements, ebt.LabeledElements, ebt.LabeledElements]:
  """
  Add projection data to node, wire and quad projection databases using unique elements.
  """
  hex_layer = stack.connectivity()
  labels = point_labels.flatten()
  hex_layer = labels[hex_layer]
  bottom = stack.bottom
  top = stack.top

  bottom_labels, top_labels = np.split(labels, 2)
  side_labels = point_labels

  def update_projections(
      proj_dict: dict[ProjectToken, list[ebt.NDElements]],
      labels: ebt.NDIndices,
      database: ebt.LabeledElements,
      elem_shape: tuple[int, int]
  ):
    for token, elem_list in proj_dict.items():
      if not token.has_geometries():
        continue
      elems = np.asarray(elem_list).reshape(elem_shape)
      remapped_elems = labels[elems]
      if token in database:
        found = database[token]
        remapped_elems = np.concatenate((found, remapped_elems), axis=0)
      unique_elems = elem.unique_elements(remapped_elems)
      database[token] = unique_elems

  # Bottom
  update_projections(bottom.projections.node_projections, bottom_labels, node_proj_database, (-1,1))
  update_projections(bottom.projections.wire_projections, bottom_labels, wire_proj_database, (-1,2))
  update_projections(bottom.projections.quad_projections, bottom_labels, quad_proj_database, (-1,4))

  # Top
  update_projections(top.projections.node_projections, top_labels, node_proj_database, (-1,1))
  update_projections(top.projections.wire_projections, top_labels, wire_proj_database, (-1,2))
  update_projections(top.projections.quad_projections, top_labels, quad_proj_database, (-1,4))

  # Sides
  update_projections(stack.projections.node_projections, side_labels, node_proj_database,(-1,1))
  update_projections(stack.projections.wire_projections, side_labels, wire_proj_database,(-1,2))
  update_projections(stack.projections.quad_projections, side_labels, quad_proj_database,(-1,4))
  return node_proj_database, wire_proj_database, quad_proj_database


def sync_stack_wire_data(
    stack: FaceStack,
    point_labels: ebt.NDIndices,
    edge_database: fd.EdgeDatabase,
    grading_database: fd.GradingDatabase
) -> tuple[fd.EdgeDatabase, fd.GradingDatabase]:
  """
  Sync mesh databases using the stack's wire data.
  """

  bottom = stack.bottom
  top = stack.top
  hex_layer = stack.connectivity()
  labels = point_labels.flatten()
  hex_layer = labels[hex_layer]

  bottom_edges = bottom.edge_map.yield_all()
  top_edges = top.edge_map.yield_all()
  side_edges = stack.yield_side_edges()

  # Sync edges
  for bottom_edge, top_edge, side_edge in zip_longest(bottom_edges, top_edges, side_edges, fillvalue=None):
    if bottom_edge is not None:
      sync_instruction(bottom_edge.instruction, hex_layer, "bottom")
      sync_edge_database(bottom_edge, edge_database)
    if top_edge is not None:
      sync_instruction(top_edge.instruction, hex_layer, "top")
      sync_edge_database(top_edge, edge_database)
    if side_edge is not None:
      sync_instruction(side_edge.instruction, hex_layer, "sides")
      sync_edge_database(side_edge, edge_database)

  # Sync gradings
  bottom_bundles = bottom.grading_map.yield_all()
  top_bundles = top.grading_map.yield_all()
  side_bundles = stack.grading_map.yield_all()

  for bottom_bundle, top_bundle, side_bundle in zip_longest(bottom_bundles, top_bundles, side_bundles, fillvalue=None):
    if bottom_bundle is not None:
      sync_instruction(bottom_bundle.instruction, hex_layer, "bottom")
      sync_grading_database(bottom_bundle, grading_database)

    if top_bundle is not None:
      sync_instruction(top_bundle.instruction, hex_layer, "top")
      sync_grading_database(top_bundle, grading_database)

    if side_bundle is not None:
      sync_instruction(side_bundle.instruction, hex_layer, "sides")
      sync_grading_database(side_bundle, grading_database)

  return edge_database, grading_database


class MergeArgs(TypedDict, total=False):
  method: Literal["qtz", "kdtree"]
  tol: float | None
  kdtree_args: lkp.KDTreeArgs
  ball_point_args: lkp.BallPointArgs


def build_blocks(  # noqa: C901, PLR0912, PLR0915 TODO @RamiroIAH: Break up this function for future maintenance
    stacks: Sequence[FaceStack],
    **block_merge_args: Unpack[MergeArgs]
  ) -> fd.BlockData:
  """Create a `BlockData` object using the target stacks."""
  # Create a global mapping based on unique nodes
  points_and_sizes = [(s.points, len(s.points)) for s in stacks]
  point_store = np.vstack([t[0] for t in points_and_sizes])

  block_merge_args.pop("points", None)
  unique_points, remapped_lookup = geom.label_points(points=point_store, **block_merge_args)

  # Hex data
  hex_element_store: list[ebt.NDElements] = []
  hex_mask_store: list[ebt.NDIndices] = []
  point_index_shift = 0 # Track added points
  num_global_elements = 0 # Track added blocks

  # Patch data for boundary
  unnamed_patch_count = count()
  patch_data_store: list[tuple[str, ebt.NDElements]] = []
  zone_lookup: dict[str, int] = {}
  zone_addressing: list[tuple[str, int]] = []

  # Projection data
  node_proj_database: dict[ProjectToken, ebt.NDElements] = {}
  wire_proj_database: dict[ProjectToken, ebt.NDElements] = {}
  quad_proj_database: dict[ProjectToken, ebt.NDElements] = {}

  # Propagation of edges and grading
  edge_database: fd.EdgeDatabase = {}
  user_bundles: fd.GradingDatabase = {}

  # Debug tracers
  unnamed_stacks = count()
  unnamed_planes = count()
  geom_tracing = {}
  block_tag_store = []

  for stack_index, stack in enumerate(stacks):

    # Get the 'section' of the global lookup for remapping this stack
    point_size = points_and_sizes[stack_index][1]
    low, high = point_index_shift, point_index_shift + point_size
    point_labels = remapped_lookup[low:high]
    point_index_shift += point_size

    # Proceed to stack planes into layers
    # Handle each plane from bottom -> top
    num_layer_blocks = stack.num_blocks

    # Debugging
    bottom_label = stack.bottom.label or f"plane_{next(unnamed_planes)}"
    top_label = stack.top.label or f"plane_{next(unnamed_planes)}"
    stack_label = stack.label or f"unnamed_stack_{next(unnamed_stacks)}"
    geom_tracer = (stack_label, bottom_label, top_label)
    geom_tracer_tag = geom_tracing.setdefault(geom_tracer, len(geom_tracing))
    block_tags = np.full(num_layer_blocks, geom_tracer_tag, config.dtype_int)
    block_tag_store.append(block_tags)

    sync_stack_wire_data(
      stack,
      point_labels,
      edge_database,
      user_bundles
    )
    sync_projections(
      stack,
      point_labels,
      node_proj_database,
      wire_proj_database,
      quad_proj_database
    )

    # Sync patch data

    # Extract the boundary faces
    bottom_bnd = stack.boundary("bottom", masked=True)
    top_bnd = stack.boundary("top", masked=True)
    side_boundary = {k:stack.boundary(k, masked=True) for k in stack.bottom.quads.boundary}

    # Assign default names
    bottom_name = stack.bottom.patch_name or f"unnamed_patch_{next(unnamed_patch_count)}"
    top_name = stack.top.patch_name or f"unnamed_patch_{next(unnamed_patch_count)}"

    # Add to store
    patch_data_store.append((bottom_name, point_labels[bottom_bnd]))
    patch_data_store.append((top_name, point_labels[top_bnd]))
    for bnd_label, bnd_faces in side_boundary.items():
      bnd_name = bnd_label or f"unnamed_boundary_patch_{next(unnamed_patch_count)}"
      patch_data_store.append((bnd_name, point_labels[bnd_faces]))

    # Assign cell zones
    if stack.cell_zone is not None:
      zone_lookup.setdefault(stack.cell_zone, len(zone_lookup))
      zone_addressing.append((stack.cell_zone, (num_global_elements, num_global_elements + num_layer_blocks)))

    # Increment block count
    hex_element_store.append(point_labels[stack.connectivity()])
    hex_mask_store.append(stack.get_mask())
    num_global_elements += num_layer_blocks

  # Propagate user grading
  global_hex_elements = np.vstack(hex_element_store).reshape(-1,8)

  grading_database: fd.GradingDatabase = {}
  grading_database.update(user_bundles)
  for bundle in user_bundles.values():
    if bundle.instruction.propagate:
      propagate_grading(
        bundle,
        hex_connect=global_hex_elements,
        grading_database=grading_database,
      )

  # Full hex mask
  masked_blocks = np.concatenate(hex_mask_store, axis=0) # 1 -> Excluded, invert to address elements

  # Filter internal faces and build boundary

  block_faces = global_hex_elements[~masked_blocks][...,indexers.HEX_FACES].reshape(-1,4)
  # Create boundary mask
  unique_face_db, unique_idx, unique_counts= np.unique(
    np.sort(block_faces), return_index=True, return_counts=True, axis=0
  )
  # Maintain order for the unique faces
  unique_faces = block_faces[unique_idx]
  boundary_mask = unique_counts == 1 # Faces that appear exactly once

  # Build unique lookup to assign tags
  patch_tag_lookup = {}
  boundary_patches = {}
  internal_patches = {}
  # Create a mask to address the unique labels for each patch
  patch_tags = np.full(unique_faces.shape[0], -1, dtype=config.dtype_int)
  for patch_label, patch_faces in patch_data_store:
    # Search patch faces in unique face database to address tag array
    patch_tag = patch_tag_lookup.setdefault(patch_label, len(patch_tag_lookup))
    patch_query = elem.unique_elements(patch_faces, return_sorted=True)
    # Array of face indices that belong to the patch
    match_ids = elem.find_elements(patch_query, unique_face_db, sort_queries=False, sort_db=False)
    if match_ids.size == 0:
      continue
    patch_tags[match_ids] = patch_tag

  # Split by tag and assign faces as patches
  for patch_label, patch_tag in patch_tag_lookup.items():
    tag_mask = patch_tags == patch_tag
    boundary_faces = unique_faces[tag_mask & boundary_mask]
    internal_faces = unique_faces[tag_mask & ~boundary_mask]
    if boundary_faces.size > 0:
      boundary_patches[patch_label] = boundary_faces
    if internal_faces.size > 0:
      internal_patches[patch_label] = internal_faces


  # Assign projection tags
  projection_label_lookup: dict[ProjectToken, int] = {}

  # Nodes
  projected_node_tags = np.full(len(unique_points), -1, dtype=config.dtype_int)
  for token, nodes in node_proj_database.items():
    label_tag = projection_label_lookup.setdefault(token, len(projection_label_lookup))
    projected_node_tags[nodes] = label_tag

  # Faces
  project_face_tags = np.full(block_faces.shape[0], -1, dtype=config.dtype_int)
  for token, faces in quad_proj_database.items():
    label_tag = projection_label_lookup.setdefault(token, len(projection_label_lookup))
    match_ids = elem.find_elements(faces, unique_face_db, sort_db=False)
    if match_ids.size > 0:
      project_face_tags[unique_idx[match_ids]] = label_tag


  # Sync wire projections
  for token, wires in wire_proj_database.items():
    for wire in wires:
      start, end = int(min(wire)), int(max(wire))
      edge = edge_database.get((start, end))
      if edge is None:
        project_edge = edges.Edge().project(token.name_1, token.name_2)
        project_edge.instruction.wire = start, end
        edge_database[(start,end)] = project_edge
      else:
        edge.project(token.name_1, token.name_2)

  projection_labels = tuple(projection_label_lookup.keys())
  geom_tracers = tuple(geom_tracing.keys())
  block_tracers = np.concatenate(block_tag_store)

  # Assign zone tags
  cell_zones, zone_tags = (), []
  if len(zone_addressing) > 0:
    # Tag blocks for zone addressing
    zone_tags = np.full(len(global_hex_elements), -1, dtype=config.dtype_int)
    # (start, size) refers to start index of section and size of section
    for label, (start, size) in zone_addressing:
      zone_tags[start:start+size] = zone_lookup[label]
    cell_zones = tuple(zone_lookup.keys())


  return fd.BlockData(
    points=unique_points,
    hex_connect=global_hex_elements,
    edge_database=edge_database,
    grading_database=grading_database,
    boundary_faces=boundary_patches,
    internal_faces=internal_patches,
    cell_zones=cell_zones,
    zone_tags=zone_tags,
    projection_labels=projection_labels,
    projected_nodes=projected_node_tags,
    projected_faces=project_face_tags,
    masked_blocks=masked_blocks,
    geom_tracers=geom_tracers,
    block_2_tracer=block_tracers
  )


if __name__ == "__main__":
  pass
