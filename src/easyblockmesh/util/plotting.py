"""Plotting functions for planar and solid geometries."""
from typing import TypedDict, Unpack

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from numpy.typing import NDArray

from easyblockmesh.create.faceplane import FacePlane
from easyblockmesh.create.facestack import FaceStack


class PlotGridOptions(TypedDict, total=False):
  node_size: int
  font_size: int
  enum_nodes: bool
  enum_quads: bool
  node_shift: int
  quad_shift: int
  fig: plt.Figure
  ax: Axes3D

  @classmethod
  def defaults(cls) -> "PlotGridOptions":
    return PlotGridOptions(
      node_size=20,
      font_size=10,
      enum_nodes=False,
      enum_quads=False,
      node_shift=0,
      quad_shift=0,
      show=False,
      fig=None,
      ax=None
    )


def plot_grid(
    points: NDArray,
    quads: NDArray,
    **options: Unpack[PlotGridOptions]
) -> tuple[plt.Figure, plt.Axes | Axes3D]:
  """
  Plot a grid made from quad elements.
  """
  default_options = PlotGridOptions.defaults()
  default_options.update(options)

  node_size = int(default_options["node_size"])
  font_size = int(default_options["font_size"])
  enum_nodes = bool(default_options["enum_nodes"])
  enum_quads = bool(default_options["enum_quads"])
  node_shift = int(default_options["node_shift"])
  quad_shift = int(default_options["quad_shift"])
  fig = default_options["fig"]
  ax = default_options["ax"]

  if fig is None:
    fig = plt.figure(figsize=(10, 8))

  if ax is None:
    ax: Axes3D = fig.add_subplot(111, projection="3d")

  # Extract 2D polygon vertices for each quad: shape (N_quads, 4, 2)
  nodes = np.asarray(points).reshape(-1,3)
  quad_polys = np.asarray(quads).reshape(-1,4)

  num_quads = len(quad_polys)
  quad_ids = np.arange(num_quads)

  quad_nodes = nodes[quad_polys]
  quad_nodes_l = np.split(quad_nodes.reshape(-1,3), num_quads, axis=0)

  # Render quads with PolyCollection
  poly_coll = Poly3DCollection(
    verts=quad_nodes_l,
    array=quad_ids,
    cmap="Blues",
    edgecolors="black",
    linewidths=1.5,
    alpha=0.6
  )

  ax.add_collection3d(poly_coll)

  # Overlay Node Dots and Node IDs
  ax.scatter(nodes[:,0], nodes[:,1], nodes[:,2], color="crimson", zorder=4, s=node_size)

  if enum_nodes:
    for node_id, (x, y, z) in enumerate(nodes):
      ax.text(
        x,y,z,
        f"N{node_id + node_shift}",
        fontsize=9,
        fontweight="bold",
        color="darkred"
      )

  # Overlay Element IDs at Quad Centroids
  if enum_quads:
    quad_centroids = quad_nodes.mean(axis=1)  # Average of 4 corner nodes
    for elem_id, (cx, cy, cz) in enumerate(quad_centroids):
      ax.text(
        cx, cy, cz,
        f"Q{elem_id + quad_shift}",
        ha="center",
        va="center",
        fontsize=font_size,
        fontweight="bold",
        color="navy"
      )

  # Formatting
  fig.suptitle("Structured Quad Mesh", fontsize=font_size, fontweight="bold")
  ax.set_xlabel("X", fontsize=font_size)
  ax.set_ylabel("Y", fontsize=font_size)
  ax.set_aspect("equal")
  ax.grid(True, linestyle=":", alpha=0.5)

  return fig, ax


def plot_arrow(
    tail: NDArray,
    tip: NDArray,
    ax: Axes3D,
) -> Line3DCollection:
  """
  Plot arrow using `ax.quiver()`.
  """
  v0 = np.asarray(tail).reshape(3)
  v1 = np.asarray(tip).reshape(3)
  x, y, z = v0
  u, v, w = v1 - v0
  return ax.quiver(x,y,z, u,v,w)


def plot_face_plane(
    fp: FacePlane,
    **options: Unpack[PlotGridOptions]
) -> tuple[plt.Figure, plt.Axes | Axes3D]:
  """
  Plot a face plane.
  """
  fig, ax = plot_grid(
    fp.points,
    fp.connectivity(),
    options=options
  )
  # Plot  normal
  c0 = fp.centroid()
  n0 = fp.normal()
  plot_arrow(
    c0,
    c0 + n0,
    ax,
    color="red"
  )
  return fig, ax


def plot_face_stack(
    stack: FaceStack,
    **options: Unpack[PlotGridOptions]
  ) -> tuple[plt.Figure, plt.Axes | Axes3D]:
  """
  Plot a face stack.
  """
  fig, ax = plot_face_plane(stack.bottom, **options)
  top_opt = options.copy()
  top_opt.update(fig=fig, ax=ax)
  plot_face_plane(stack.top, **top_opt)
  c0 = stack.bottom.centroid()
  c1 = stack.top.centroid()
  plot_arrow(c0, c1, ax, color="blue")
  return fig, ax


if __name__ == "__main__":
  pass



