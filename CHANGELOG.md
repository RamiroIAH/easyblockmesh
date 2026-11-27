# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased](https://github.com/RamiroIAH/easyblockmesh/compare/)

## [0.1.0] - 2026-11-24
### Added
- Initial 2D mesh generators/factories:
  - `TransfiniteGrid`
  - `HoopGrid`
  - `CartesianGrid`
  - `ogrid_four_core`
  - `face`
  - `block`
- CAD-like operations for creating hexahedral structures:
  - `extrude`
  - `revolve`
  - `sweep`
  - `loft`
  - `rectangular_pattern`
  - `circular_pattern`
- Automatic grading and edge propagation mechanics.
- OpenFOAM `blockMeshDict` assembler and writer.

## [0.1.1] - 2026-11-26
### Added
- Changelog
- Lookup and pattern tests.
- GitHub link on the mesh footer.
### Fixed
- Fixed the `circular_pattern` and `rectangular_pattern` implementations.
- Fixed an `IndexError` when extracting top and bottom faces from `hex_points` in `easyblockmesh.create.flat.single.block`.