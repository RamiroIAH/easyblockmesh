"""
Formatting functions for OpenFOAM data representations.
"""
import io
import textwrap
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from easyblockmesh.settings import config

NEW_LINE = "\n"
BLANK_SPACE = " "


def indent(
    text: str,
    n_tabs: int=1
) -> str:
  """
  Indents string using the built-in textwrap.indent function.
  """
  if n_tabs <= 0:
    return text
  prefix = "\t" * n_tabs
  return textwrap.indent(text, prefix)


class Formatter:
  """
  Takes in an object to process data and output a string representation.
  """
  def __call__(self, obj: Any) -> str: ... # noqa: ANN401


def apply_formatter(
    formatter: Formatter,
    obj: Any  # noqa: ANN401
) -> str:
  """
  Apply a formatting function to the target object. If object is a string, return the object.
  """
  if isinstance(obj, str):
    return obj
  return formatter(obj)


def foam_vector(
    vector: ArrayLike,
    *,
    n_indent: int = 1,
    precision: int | None = None,
    end_semicolon: bool =False
) -> str:
  """
  Format a 1D or 2D array into OpenFOAM vector / list of vectors format.
  """
  prec = max(int(precision), 1) if precision is not None else config.write_precision
  arr = np.asarray(vector)
  max_ndim = 2
  if arr.ndim > max_ndim:
    msg = f"Vector to write must have dim <= 2 (got {arr.ndim})."
    raise ValueError(msg)

  end_semicolon_str = ";" if end_semicolon else ""
  if arr.size == 0:
    return "()" + end_semicolon_str

  fmt = f"%.{prec}g"
  buf = io.StringIO()
  if arr.ndim == max_ndim - 1:
    # Reshape 1D to 2D row vector so savetxt handles it uniformly
    np.savetxt(buf, arr.reshape(1, -1), fmt=fmt, delimiter=" ")
    content = buf.getvalue().strip()
    return f"({content}){end_semicolon_str}"

  if arr.ndim == max_ndim:
    np.savetxt(buf, arr, fmt=fmt, delimiter=" ")
    # Split lines from buffer and wrap each in OpenFOAM parentheses
    lines = buf.getvalue().strip().split("\n")
    formatted_body = "\n".join(f"({line})" for line in lines)
    return f"(\n{indent(formatted_body, n_indent)}\n){end_semicolon_str}"

  raise ValueError("Expected a vector with ndim <= 2.")


def foam_list(
    iterable: Iterable,
    *,
    n_indent: int = 1,
    sep: str = BLANK_SPACE,
    end_semicolon: bool = True,
    hanging: bool = True,
    formatter: Formatter = str
) -> str:
  """
  Format iterable into an OpenFOAM list.
  """
  list_content = sep.join(apply_formatter(formatter, x) for x in iterable)
  end_semicolon_str = ";" if end_semicolon else ""
  if not hanging:
    return "(" + list_content + ")" + end_semicolon_str
  return "(" + "\n" + indent(list_content, n_indent) + "\n" + ")" + end_semicolon_str


def autoformat_entry(obj: ArrayLike | NDArray | Iterable) -> str:
  """
  Attempt to format objects for OpenFOAM representation. The following logic is used:

  - If the object is an array-like or NDArray, format using `foam_vector()`.
  - If the object is an iterable, format its contents using `foam_list()`.
  - Any other condition falls back to `str()`.
  """
  if isinstance(obj, str):
    return obj

  is_array_like = isinstance(obj, np.ndarray) or hasattr(obj, "__len__")
  if is_array_like:
    try:
      arr_like = np.asarray(obj)
      return foam_vector(arr_like)
    except ValueError: # Fallback to iterable
      pass

  is_iterable = hasattr(obj, "__iter__")
  if is_iterable:
    return foam_list(obj)

  return str(obj) # Fallback to string repr


def foam_dict(
    mapping: Mapping[str, Any],
    *,
    name: str | None = None,
    n_indent: int = 1,
    sep: str = NEW_LINE,
    entry_semicolon: bool = True,
    hanging: bool = True,
    formatters: Mapping[str, Formatter] | Formatter = str,
) -> str:
  """
  Format key-value mapping into an OpenFOAM dictionary. Optionally provide a dictionary
  with formatting functions to format individual entries.
  """
  entry_semicolon_str = ";" if entry_semicolon else ""
  if callable(formatters):
    def format_entry(k: str, v: Any) -> str: # noqa: ANN401
      k = str(k)
      return k + BLANK_SPACE + formatters(v) + entry_semicolon_str
  else:
    def format_entry(k: str, v: Any) -> str: # noqa: ANN401
      format_map = dict(formatters)
      k = str(k)
      return k + BLANK_SPACE + format_map.get(k, str)(v) + entry_semicolon_str

  content = [format_entry(k, v) for k, v in mapping.items()]
  str_name = ""
  if name is not None:
    str_name = str(name)

  dict_content = sep.join(content)
  if not hanging:
    return "{" + dict_content + "}"

  return str_name + "\n" + "{" + "\n" + indent(dict_content, n_indent) + "\n" + "}"


if __name__ == "__main__":
  pass
