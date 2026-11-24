"""
Handles global configuration behavior.
"""
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Literal, TypedDict, Unpack

import numpy as np
from numpy.typing import DTypeLike


class ConfigDict(TypedDict, total=False):
    write_precision: int
    merge_tol: float
    vsmall: float
    dtype_int: DTypeLike
    dtype_float: DTypeLike


CONFIG_TEMPLATES: dict[str, ConfigDict] = {
  "standard": {
    "write_precision": 6,
    "merge_tol": 1e-6,
    "vsmall": 1e-12,
    "dtype_int": np.int64,
    "dtype_float": np.float64,
  },
  "high_precision": {
    "write_precision": 12,
    "merge_tol": 1e-9,
    "vsmall": 1e-15,
    "dtype_int": np.int64,
    "dtype_float": np.float64,
  },
  "fast": {
    "write_precision": 4,
    "merge_tol": 1e-4,
    "vsmall": 1e-8,
    "dtype_int": np.int32,
    "dtype_float": np.float32,
  },
}


@dataclass(slots=True)
class LibraryConfig:
  """
  Global configuration state for geometry and mesh generation.
  """
  write_precision: int = 6 # write precision
  merge_tol: float = 1e-6 # node merging
  vsmall: float = 1e-12 # A small value (ideally used to compare near zero)

  # Global default dtypes control
  dtype_int: DTypeLike = np.int64
  dtype_float: DTypeLike = np.float64


  def load_default(self) -> None:
    """
    Load default configuration. Same as the 'standard' template.
    """
    self.write_precision: int = 6
    self.merge_tol: float = 1e-6
    self.vsmall: float = 1e-12
    self.dtype_int: DTypeLike = np.int64
    self.dtype_float: DTypeLike = np.float64

  def load_config(self, config: ConfigDict) -> None:
    """
    Load custom configuration.
    """
    for key, value in config.items():
      setattr(self, key, value)
    return self

  def load_template(self, config_name: Literal["standard", "high_precision", "fast"]) -> None:
    """
    Load configuration from `settings.CONFIG_TEMPLATES`.
    """
    self.load_config(CONFIG_TEMPLATES[config_name])

  def as_dict(self) -> ConfigDict:
    """
    Return the current configuration as a dictionary.
    """
    return asdict(self)

  @contextmanager
  def temporary(
    self,
    config_template: str | None=None,
    **config: Unpack[ConfigDict]
) -> Generator[None, None, None]:
    """
    Context manager to temporarily override settings configuration within a safe scope.

    Example:
        ```
        with config.temporary(vsmall=1e-8, dtype_float=np.float64):
            n0 = base.normal() # will use config dtypes
        ```
    """
    user_config = None
    if found_config := CONFIG_TEMPLATES.get(config_template):
      user_config = found_config
    elif config:
      user_config = config
    else:
      raise TypeError("Expected config template or dict for config (could not resolve)")
    # Capture original values
    original = self.as_dict()
    for key, value in user_config.items():
      if key not in original:
        msg = f"Unknown configuration option: '{key}'"
        raise AttributeError(msg)
      setattr(self, key, value)

    try:
      yield
    finally:
      # Restore original values even if an exception occurs
      for key, value in original.items():
        setattr(self, key, value)

# Config singleton
config = LibraryConfig()


if __name__ == "__main__":
  pass
