"""Constants to access library definitions and OpenFOAM's block mesh definitions."""
import easyblockmesh.ebtyping.ebtypes as ebt

# OpenFOAM

V0: ebt.VertexIndex = 0
V1: ebt.VertexIndex = 1
V2: ebt.VertexIndex = 2
V3: ebt.VertexIndex = 3
V4: ebt.VertexIndex = 4
V5: ebt.VertexIndex = 5
V6: ebt.VertexIndex = 6
V7: ebt.VertexIndex = 7

VERTEX_SET: tuple[ebt.VertexIndex] = (V0, V1, V2, V3, V4, V5, V6, V7)

# x1-direction
EDGE_0: ebt.EdgeDefinition =  (V0, V1)
EDGE_1: ebt.EdgeDefinition =  (V3, V2)
EDGE_2: ebt.EdgeDefinition =  (V7, V6)
EDGE_3: ebt.EdgeDefinition =  (V4, V5)

# x2-direction
EDGE_4: ebt.EdgeDefinition =  (V0, V3)
EDGE_5: ebt.EdgeDefinition =  (V1, V2)
EDGE_6: ebt.EdgeDefinition =  (V5, V6)
EDGE_7: ebt.EdgeDefinition =  (V4, V7)

# x3-direction
EDGE_8: ebt.EdgeDefinition =  (V0, V4)
EDGE_9: ebt.EdgeDefinition =  (V1, V5)
EDGE_10: ebt.EdgeDefinition = (V2, V6)
EDGE_11: ebt.EdgeDefinition = (V3, V7)

EDGE_SET: tuple[ebt.EdgeDefinition] = (
  EDGE_0,
  EDGE_1,
  EDGE_2,
  EDGE_3,
  EDGE_4,
  EDGE_5,
  EDGE_6,
  EDGE_7,
  EDGE_8,
  EDGE_9,
  EDGE_10,
  EDGE_11

)

AXIS_1_EDGES: tuple[ebt.EdgeDefinition] = EDGE_SET[:4]
AXIS_2_EDGES: tuple[ebt.EdgeDefinition] = EDGE_SET[4:8]
AXIS_3_EDGES: tuple[ebt.EdgeDefinition] = EDGE_SET[8:]

# https://doc.cdirect/openfoam/user-guide-v13/blockmesh
# OpenFOAM standard face order with normal pointing towards local axis
#
#                                                              Points into hex:
LEFT  : ebt.FaceDefinition = (V0, V3, V7, V4)  # in
RIGHT : ebt.FaceDefinition = (V1, V2, V6, V5)  # out
FRONT : ebt.FaceDefinition = (V0, V4, V5, V1)  # in
BACK  : ebt.FaceDefinition = (V3, V7, V6, V2)  # out
BOTTOM: ebt.FaceDefinition = (V0, V1, V2, V3)  # in
TOP   : ebt.FaceDefinition = (V4, V5, V6, V7)  # out

FACE_NAMES: tuple[str] = ("left", "right", "front", "back", "bottom", "top")

FACE_SET: tuple[ebt.FaceDefinition] = (
  LEFT,
  RIGHT,
  FRONT,
  BACK,
  BOTTOM,
  TOP
)

FACE_MAP: dict[str, ebt.FaceDefinition] = {
  "left": LEFT,
  "right" :RIGHT,
  "front": FRONT,
  "back": BACK,
  "bottom": BOTTOM,
  "top": TOP
}

AXIS_0: ebt.AxisIndex = 0
AXIS_1: ebt.AxisIndex = 1
AXIS_2: ebt.AxisIndex = 2

AXIS_SET: tuple[ebt.AxisIndex, ebt.AxisIndex, ebt.AxisIndex] = (AXIS_0, AXIS_1 ,AXIS_2)

AXES: dict[ebt.AxisIndex, tuple[ebt.EdgeDefinition]] = dict(
  zip(AXIS_SET, (AXIS_1_EDGES, AXIS_1_EDGES, AXIS_1_EDGES), strict=True)
)

EDGE_TO_AXIS_MAP: dict[ebt.EdgeIndex, ebt.AxisIndex] = {

  # Edge indices to axis indices
  0:0,
  1:0,
  2:0,
  3:0,
  4:1,
  5:1,
  6:1,
  7:1,
  8:2,
  9:2,
  10:2,
  11:2,
}

AXIS_TO_EDGE_MAP: dict[ebt.AxisIndex, tuple[ebt.EdgeIndex]] = {
  # Axis indices to edge indices
  0: (0, 1, 2, 3),
  1: (4, 5, 6, 7),
  2: (8, 9, 10, 11)
}

# Geometry model

QUAD_FRONT: ebt.EdgeDefinition = EDGE_0
QUAD_RIGHT: ebt.EdgeDefinition = EDGE_5
QUAD_BACK: ebt.EdgeDefinition = EDGE_1[::-1] # Reverse to maintain loop order
QUAD_LEFT: ebt.EdgeDefinition = EDGE_4[::-1]

QUAD_LOOP: tuple[ebt.EdgeDefinition] = (
  QUAD_FRONT,
  QUAD_RIGHT,
  QUAD_BACK,
  QUAD_LEFT
)

QUAD_CORNERS: tuple[ebt.VertexIndex] = (V0, V1, V2, V3)

QUAD_FRONT_LEFT: ebt.VertexIndex = QUAD_CORNERS[0]
QUAD_FRONT_RIGHT: ebt.VertexIndex = QUAD_CORNERS[1]
QUAD_BACK_RIGHT: ebt.VertexIndex = QUAD_CORNERS[2]
QUAD_BACK_LEFT: ebt.VertexIndex = QUAD_CORNERS[3]

EDGE_TO_CORNER_MAP = { # Edge index to side index
  0:0,
  1:2,
  2:2,
  3:0,
  4:3,
  5:1,
  6:1,
  7:3,
  8:0,
  9:1,
  10:2,
  11:3
}

FACE_TO_CORNER_MAP = {
  0:3,
  1:1,
  2:0,
  3:2,
}

HEX_FACES: tuple[ebt.FaceDefinition] = (
  LEFT[::-1], # Reverse to have normal going out of the volume
  RIGHT,
  FRONT[::-1],
  BACK,
  BOTTOM[::-1],
  TOP
)

# Aligned with quad loop
SIDE_FACES: tuple[ebt.FaceDefinition] = (
  HEX_FACES[2],
  HEX_FACES[1],
  HEX_FACES[3],
  HEX_FACES[0]
)


SIDE_EDGE_LOOP: tuple[tuple[ebt.EdgeDefinition, ebt.EdgeDefinition]] = (
  (EDGE_8,EDGE_9),
  (EDGE_9,EDGE_10),
  (EDGE_10,EDGE_11),
  (EDGE_11,EDGE_8)
)

if __name__ == "__main__":
  pass
