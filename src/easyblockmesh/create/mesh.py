"""
Create a mesh.
"""
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import chain
from typing import Self, Unpack

import numpy as np
from numpy.typing import ArrayLike, NDArray

import easyblockmesh.core.assemble as meshassemble
import easyblockmesh.core.geometry as geom
import easyblockmesh.core.mesh as meshwrite
import easyblockmesh.foam.blockmeshutil as meshutil
from easyblockmesh.create.facestack import CrossSections, FaceStack
from easyblockmesh.foam import edges
from easyblockmesh.foam.foamdata import BlockData
from easyblockmesh.settings import config


@dataclass(slots=True)
class MeshMeta:
  """
  Stores user-defined patches, searchable objects and blockMesh file metadata.
  """
  boundary_patches: list[meshutil.FoamDict] = field(default_factory=list)
  geometry: list[meshutil.FoamDict] = field(default_factory=list)
  default_patch: meshutil.FoamDict|None = None
  scale: float = 1.0
  grading_method: meshwrite.GradingMethods = "simple"

  def add_patch(
      self,
      patch_name: str,
      patch_type: str="patch",
      **patch_entries: str
  ) -> meshutil.FoamDict:
    """
    Add a patch to the mesh.
    """
    patch = meshutil.patch(patch_name, patch_type).set_entries(**patch_entries)
    self.boundary_patches.append(patch)
    return patch

  def add_searchable_geometry(
      self,
      geom_name: str,
      geom_type: meshutil.SearchableObjects | str,
      **geom_entries: str
  ) -> meshutil.FoamDict:
    """
    Add a searchable object to the mesh.
    """
    sgeom = meshutil.searchable_geometry(geom_name, geom_type).set_entries(**geom_entries)
    self.geometry.append(sgeom)
    return sgeom

  def add_trisurface(
      self,
      geom_name: str,
      file: str,
      **geom_entries: str
  ) -> meshutil.FoamDict:
    """
    Add a tri-surface geometry object to the mesh.
    """
    tri_surf = meshutil.trisurface_mesh(geom_name, file).set_entries(**geom_entries)
    self.geometry.append(tri_surf)
    return tri_surf


@dataclass
class MeshEditor(geom.CompositeMixin):
  """
  A container for FaceStack objects with mesh building capabilities.
  """
  stacks: list[FaceStack] = field(default_factory=list)
  meta: MeshMeta = field(default_factory=MeshMeta)
  merge_options: meshassemble.MergeArgs = field(default_factory=meshassemble.MergeArgs)

  def add(self, *stacks: FaceStack) -> Self:
    self.stacks.extend(s for s in stacks if isinstance(s, FaceStack))
    return self

  def assemble(self) -> BlockData:
    return meshassemble.build_blocks(self.stacks, **self.merge_options)

  def write(
      self,
      filepath: str,
      **version_args: Unpack[meshutil.VersionArgs]
  ):
    meshwrite.write_block_mesh(
      filepath,
      self.assemble(),
      self.meta.boundary_patches,
      self.meta.geometry,
      self.meta.default_patch,
      self.meta.grading_method,
      self.meta.scale,
      **version_args
    )

  @property
  def parts(self) -> Iterator[edges.Edge | CrossSections]:
    yield from chain(fs.parts for fs in self.stacks)

  @property
  def points(self) -> NDArray:
    to_stack = [fs.points for fs in self.stacks if fs.has_points()]
    if len(to_stack) == 0:
      return np.array([], config.dtype_float)
    return np.vstack(to_stack)

  @points.setter
  def points(self, points: ArrayLike):
    pts = geom.match_point_size(self.points, points, "Mesh")
    shift = 0
    for part in self.parts:
      if part.has_points():
        num_pts = part.num_points
        part.points = pts[shift : shift + num_pts].copy()
        shift += num_pts


if __name__ == "__main__":
  pass


