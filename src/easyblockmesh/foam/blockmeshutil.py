"""
Utility objects for OpenFOAM blockMeshDict data representations.
"""
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, Self, TypedDict, Unpack

import numpy as np
from numpy.typing import ArrayLike

import easyblockmesh.ebtyping.ebtypes as ebt
import easyblockmesh.foam.formatters as ffmt
from easyblockmesh.foam import grading
from easyblockmesh.foam.foamobject import FoamObject


@dataclass(slots=True)
class ProjectToken(FoamObject):
  """
  Represents a projection label or label pair. Can be used as a hashable key.
  """
  name_1: str | None = None
  name_2: str | None = None
  project_type: Literal["project", "projectCurve"] = "project"

  def __post_init__(self):
    self.set_geometries(self.name_1, self.name_2)
    self.validate()

  def validate(self) -> Self:
    """
    Check that the projection type is valid.
    """
    valid_proj_types = ("project", "projectCurve")
    if self.project_type not in valid_proj_types:
      msg = f"Invalid project type '{self.project_type}'. Valid types: {valid_proj_types}"
      raise ValueError(msg)
    return self

  def set_geometries(
      self,
      name_1: str | None = None,
      name_2: str | None = None
  ) -> None:
    """
    Set the target geometry name(s).
    """
    self.name_1: str|None = str(name_1) if name_1 is not None else None
    self.name_2: str|None = str(name_2) if name_2 is not None else None
    self.validate()

  def has_geometries(self) -> bool:
    """
    Returns true if the token has at least one geometry.
    """
    return any((self.name_1, self.name_2))

  def geometries_foam_repr(self) -> str:
    """
    Returns the OpenFOAM's representation of the project token:
        ```
        ... (sphere1 cylinder1)
        ```
    """
    return f"({' '.join(self.geometries)})"

  def foam_repr(
      self,
      target_repr: str | None = None,
      *,
      is_face: bool = False
  ) -> str:
    if not self.has_geometries():
      return ""
    if target_repr:
      target_repr = f" {target_repr} "
    if is_face:
      return f"{self.project_type}{target_repr}{self.geometries[0]}"
    return f"{self.project_type}{target_repr}{self.geometries_foam_repr()}"

  @property
  def geometries(self) -> tuple[str]:
    return tuple(x for x in (self.name_1, self.name_2) if isinstance(x, str))

  def __hash__(self) -> int:
    self.validate()
    return hash(frozenset(self.geometries))

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, type(self)):
      return NotImplemented
    return frozenset(self.geometries) == frozenset(other.geometries)

  def __repr__(self) -> str:
    return str(self.geometries)


def format_edge(
    edge_type: str,
    wire: ebt.Wire,
    options: str | None = None,
    edge_points: ArrayLike | None = None,
    edge_name: str | None = None,
    project_token: ProjectToken = None
) -> str:
  """
  Format data into the edge representation of an edge:
    ```
    arc 0 1 (0.241 0.032 0.232)
    project 0 1 (sphere)
    project 0 1 (sphere cylinder)
    ...
    ```
  """
  start, end = wire
  edge_name_str = ""
  if edge_name is not None:
    edge_name_str = f"name {edge_name} "

  if project_token is not None and project_token.has_geometries():
    return edge_name_str + project_token.foam_repr(f"{start} {end}")

  if edge_points is None:
    edge_points = []

  pts = np.atleast_2d(edge_points)
  n_pts = len(pts)
  if n_pts == 0:
    return ""

  edge_type_str = str(edge_type).lower()
  if edge_type_str == "arc":
    pts = pts.reshape(3)

  options_str = f" {options} " if options is not None else " "

  return f"{edge_name_str}{edge_type_str} {start} {end}{options_str}{ffmt.foam_vector(pts)}"


def format_block(
    block_ids: ArrayLike,
    block_splitting: ArrayLike,
    block_grading: Sequence[grading.GradingDescriptor],
    zone: str|None=None
) -> str:
  """
  Format data into the hex representation of a block:
    ```
    hex (0 1 2 3 4 5 6 7) (10 10 10) (1.3 2.4 23)
    ...
    ```
  """
  nodes = np.asarray(block_ids, int).flatten()
  density_arr = np.asarray(block_splitting, int).flatten()

  exp_num_nodes = 8
  exp_num_density = 3
  exp_num_simple_grading = 3
  exp_num_edge_grading = 12

  num_nodes = len(nodes)
  num_density = len(density_arr)

  if num_nodes != exp_num_nodes:
    msg = f"Block node indices must be a sequence of 8 integers, got {num_nodes}"
    raise ValueError(msg)

  if num_density != exp_num_density:
    msg = f"Block splitting must be a sequence of 3 integers, got {num_density}"
    raise ValueError(msg)

  num_grading = len(block_grading)
  is_simple_grading = num_grading == exp_num_simple_grading
  is_edge_grading = num_grading == exp_num_edge_grading

  if not is_edge_grading and not is_simple_grading:
    msg = f"Block grading must be a sequence of 3 or 12 items, got {num_grading}"
    raise ValueError(msg)

  grading_type_str = "edgeGrading" if is_edge_grading else "simpleGrading"

  nodes_str = ffmt.foam_vector(nodes)
  density_str = ffmt.foam_vector(density_arr)

  zone_str = str(zone) if zone else ""
  contains_multi_grading = any(gd.is_multi() for gd in block_grading)

  str_sep = ffmt.NEW_LINE
  if not contains_multi_grading:
    str_seq = (gd.foam_repr() for gd in block_grading)
    str_sep = ffmt.BLANK_SPACE

  else:
    if is_edge_grading:
      axis_str = [""]*12
      axis_str[0] = "// X1\n"
      axis_str[4] = "// x2\n"
      axis_str[8] = "// x3\n"
    else:
      axis_str = ("// X1\n", "// X2\n", "// X3\n")

    str_seq = [s + x.foam_repr() for s, x in zip(axis_str, block_grading, strict=True)]

  grading_seq_str = ffmt.foam_list(str_seq, sep=str_sep, end_semicolon=False, n_indent=2)
  return f"hex {nodes_str} {zone_str} {density_str} {grading_type_str} {grading_seq_str}"


@dataclass
class FoamDict(FoamObject):
  """
  Container that represents a OpenFOAM dictionary.
  """
  entries: Mapping[str, Any] = field(default_factory=dict)
  name: str | None = None
  formatters: Mapping[str, ffmt.Formatter] = field(default_factory=dict)
  default_formatter: ffmt.Formatter = ffmt.autoformat_entry

  @classmethod
  def from_keywords(cls, **entries: str) -> "FoamDict":
    """
    Create a searchable geometry using keywords as entries.
    """
    return cls(entries)

  def as_dict(self) -> dict[str, str]:
    """
    Return the content of the OpenFOAM dictionary as a Python dictionary.
    """
    return dict(self.entries)

  def rename(self, new_name: str) -> Self:
    """
    Rename the current dictionary.
    """
    self.name = str(new_name)
    return self

  def set_entries(self, **entries: str) -> Self:
    """
    Add or set entries by updating current entry mapping.
    """
    old_entries = self.as_dict()
    old_entries.update(entries)
    self.entries = old_entries
    return self

  def set_formatters(self, **formatters: ffmt.Formatter) -> Self:
    """
    Add or set formatting functions by updating current formatter mapping.
    """
    old_formatters = dict(self.formatters)
    old_formatters.update(formatters)
    self.formatters = old_formatters
    return self

  def foam_repr(self) -> str:
    return ffmt.foam_dict(
      mapping=self.as_dict(),
      name=self.name,
      sep=ffmt.NEW_LINE,
      formatters=self.formatters if len(self.formatters) > 0 else self.default_formatter
    )

  def copy(self) -> Self:
    return deepcopy(self)

  def __hash__(self) -> int:
    return hash(self.name)

  def __repr__(self) -> str:
    return self.foam_repr()


def patch(
    patch_name: str = "default_patch",
    patch_type: str = "patch"
) -> FoamDict:
  """
  Represents an blockMeshDict patch dictionary.
  """
  patch_dict = FoamDict(name=patch_name)
  patch_dict.set_entries(type=patch_type)
  patch_dict.set_formatters(faces=ffmt.foam_vector)
  return patch_dict


SearchableObjects = Literal[
  "searchableBox",
  "searchableCone",
  "searchableCylinder",
  "searchableDisk",
  "searchableExtrudedCircle",
  "searchablePlane",
  "searchablePlate",
  "searchableRotatedBox",
  "searchableSphere",
  "searchableSurfaceCollection",
  "searchableSurfaceWithGaps"
]


def searchable_geometry(
    geom_name: str,
    geom_type: SearchableObjects | str
) -> FoamDict:
  """
  Represents an OpenFOAM searchable geometry dictionary.
  """
  sgeom_dict = FoamDict(name=geom_name)
  sgeom_dict.set_entries(type=geom_type)
  return sgeom_dict


def trisurface_mesh(
    geom_name: str,
    file: str
) -> FoamDict:
  """
  Represents an OpenFOAM triSurfaceMesh geometry dictionary.
  """
  tri = FoamDict(name=geom_name)
  tri.set_entries(file=file)
  return tri


class VersionArgs(TypedDict, total=False):
  class_type: Literal["dictionary"]
  location: Literal["system"]
  object: Literal["blockMeshDict"]
  version: Literal["v2606", "14"]

  @classmethod
  def defaults(cls) -> "VersionArgs":
    return VersionArgs(
      class_type="dictionary",
      location="system",
      object="blockMeshDict",
      version="14"
    )


def get_foam_dist(version_args: VersionArgs) -> str:
  """
  Resolve the OpenFOAM distribution ('esi' or 'org') from the current version
  arguments. If cannot resolve, fallback to 'org'.
  """
  v = version_args.get("version", "org").lower()
  if v.startswith("v"):
    return "esi"
  return "org"


def format_convert_to_meters(factor: ebt.Scalar, **version_args: Unpack[VersionArgs]) -> str:
  """
  Returns the scale representation inside blockMeshDict depending on distribution ('org' or 'esi').
  For more information, see `easyblockmesh.foam.blockmeshutil.get_foam_dist()`.
  """
  dist = get_foam_dist(version_args)
  if dist == "esi":
    return f"scale {factor};"
  return f"convertToMeters {factor};"


def format_foam_header(
    **version_args: Unpack[VersionArgs]
) -> str:
  """
  Generates standard OpenFOAM file banner header with custom formatting options.
  """
  v_args = VersionArgs.defaults()
  v_args.update(version_args)

  dist = get_foam_dist(v_args)
  v = v_args["version"]
  class_ = v_args["class_type"]
  loc = v_args["location"]
  obj = v_args["object"]

  h_esi = rf"""
/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  {v:<38}|
|   \\  /    A nd           | Website:  www.openfoam.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {class_};
    location    "{loc}";
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
"""

  h_org = rf"""
/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  {v}
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       {class_};
    location    {loc};
    object      {obj};
}}
"""
  if dist == "esi":
    return h_esi
  return h_org


def library_footer() -> str:
  footer = \
"""
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
// Generated with easyblockmesh. https://github.com/RamiroIAH/easyblockmesh
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
"""
  return footer


if __name__ == "__main__":
  pass
