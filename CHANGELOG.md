# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/), and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html) as a guide.

## [Unreleased]

### Added

### Changed

### Deprecated

### Removed

### Fixed

### Security

## [0.16.2] - 2026-12-30

### Fixed

- Fixed excessive neutron production in inelastic scattering. The ACE converter could interpret a pointer to an energy-dependent yield table as the number of emitted neutrons. MC/DC now uses the tabulated yield for secondary neutron sampling and production rates, from [@ilhamv]
- Corrected continuous-energy neutron elastic scattering by using classical kinematics consistently throughout the collision. Time of flight still uses relativistic speeds, from [@ilhamv]
- Fixed proton transport for materials defined by elemental composition. MC/DC now expands elements into their constituent nuclides before loading proton data, from [@hansenkyle]
- Fixed `--caching` so CPU Numba runs can reuse the compiled source loop across runs, from [@steps-re]
- Restricted Docker image publication to `mcdc-project/mcdc` so pushes to forks no longer fail the publish job, from [@braxtoncuneo]

### Changed

- **Continuous-energy neutron data now require `mcdc-data` v0.2.0.** Download updated neutron files from the [MC/DC Data Library](https://doi.org/10.5281/zenodo.24672290) or regenerate them from ACE with the updated converter. Photon, electron, proton, and atomic relaxation files remain compatible with both v0.1.0 and v0.2.0, from [@ilhamv]
- MC/DC now checks `MCDC_LIB` during model compilation and reports missing transport data files together, from [@hansenkyle]
- CPU and CUDA regression workflows now cover pushes and pull requests targeting `patch`. CUDA tests run on self-hosted NVIDIA runners and exclude pull requests from forks, from [@braxtoncuneo]

### Added

- Added SINBAD validation results for FNG/TUD SiC and OKTAVIAN Si-60 to the MC/DC-VVP documentation, along with guides to running studies and contributing cases, from [@ilhamv]

## [0.16.1] - 2026-12-05

### Fixed

- Fixed GPU transport compilation on AMD GPUs by replacing a binary search unsupported by Numba's HIP target, from [@braxtoncuneo]

### Changed

- MC/DC follows Harmonize's GPU platform selection, including `HARMONIZE_PLATFORM` when supported, from [@braxtoncuneo]
- GPU regression tests default to `separate` state storage and accept `--gpu_state_storage` to test other modes. Four regression cases now run with the two batches required on GPUs, from [@braxtoncuneo]
- Updated the contributor templates and release process, including a manual citation check before publication, from [@ilhamv]

## [0.16.0] - 2026-12-01

Given the scope of this release, the entries below summarize the main changes for convenience. See the [original changelog at `f98bf087`](https://github.com/mcdc-project/mcdc/blob/f98bf0877e21057d82b58262399ef9f3a16d4772/CHANGELOG.md#unreleased) and the [GPU fixes at `bbe00e65`](https://github.com/mcdc-project/mcdc/blob/bbe00e65e47e0da5fb6d84ea15c2a6852fb93f42/CHANGELOG.md#unreleased) for the detailed entries.

### Added

- **Multiparticle transport.** Simulate photons and coupled photon–electron showers, including pair production, atomic relaxation, and bremsstrahlung. Proton transport now includes nuclear reactions, secondary particles, energy loss, and multiple Coulomb scattering, from [@DouglasHouser] and [@ethan-lame]
- **Sources and geometry.** Define piecewise-linear source distributions in space, time, and angle, and correlate source energy with emission angle. Model cones by half-angle and move delayed-neutron precursors with their cells using `Cell.move_product()`, from [@ilhamv]
- **Weight windows.** Set windows by particle species, time, and direction. Supply lower, target, and upper weights in the last dimension of one array. Particles outside the grid skip splitting and roulette, from [@nglaser3]
- **Verification and examples.** Explore published MC/DC-VVP results and the pulsed Kobayashi dogleg tutorial with fission and an outlet detector. A proton beam example illustrates charged-particle transport, from [@ilhamv] and [@ethan-lame]
- **Regression tests and coverage.** Added photon–electron cascade and energy-deposition regressions and Coveralls reporting, from [@DouglasHouser] and [@nglaser3]

### Changed

- **Data libraries.** Regenerate older native libraries with the documented `mcdc-data` converters for neutrons, photons, electrons, and protons. Neutron and proton conversion can run in parallel with MPI. Small probability normalization discrepancies produce a warning recorded in the output file, from [@ilhamv], [@ethan-lame], [@hansenkyle], [@melekderman], [@nglaser3], and [@DouglasHouser]
- **Transport settings.** Source species activate automatically. Replace `set_transported_particles` with per-species settings such as `simulation.settings.photon_transport.active`. Electron ionization follows the lower-energy electron first by default, from [@ilhamv] and [@melekderman]
- **Material inputs.** Replace `element_composition` and `nuclide_composition` with a single `number_density` mapping. You can mix elements and nuclides, supply `mass_density`, or use `mass_fractions` with a total `density`, from [@hansenkyle]
- **Execution.** Data-heavy models compile faster, and sampling from many sources takes less time. A change to angular sampling can change individual particle histories for the same random seed, from [@ilhamv] and [@nglaser3]
- **GPU execution.** Updated the transport kernels for the current data model and Harmonize runtime and checked GPU results against CPU regressions. Fixed-source GPU runs now require `N_batch >= 2` for uncertainty estimates, from [@braxtoncuneo] and [@ilhamv]
- **Tallies.** Surface-crossing tallies now accept mesh filters. Collision tallies are now called interaction tallies and cover both discrete and condensed interactions. For large MPI tallies, use `tally_reduction_chunks` to split reductions into smaller messages, from [@massimolarsen] and [@ilhamv]
- **Uncertainty estimates.** Tally variances use more stable statistics across MPI ranks. Fixed-source runs with multiple time censuses require `N_batch >= 2`. MC/DC checks batch-count requirements when the run starts, from [@ilhamv] and [@braxtoncuneo]
- **Runs and output.** HDF5 output records performance metrics, data-loading time, and the Git revision. Replace `--runtime_output` with `--no-tally_output` for runs without tally output. Use `--N_active` to override the number of active eigenvalue cycles, from [@ilhamv] and [@melekderman]

### Removed

- **GPU kernel caching.** Disabled caching for the GPU `source_loop` and `bank_active_particle` functions, from [@braxtoncuneo]

### Fixed

- **Data and tracking.** Corrected delayed-neutron precursor group indexing, neutron ACE interpolation defaults, and sampling at the first point of tabulated distributions. Fixed element-density mix-ups such as counting chromium as carbon, loss of very low kinetic energies, and particles getting stuck on quadratic surfaces. Corrected proton stopping-power units, from [@hansenkyle], [@ilhamv], [@melekderman], and [@massimolarsen]
- **Electron transport.** Corrected excessive large-angle scattering, ionization energy sampling, and energy units and elastic cross sections in electron data conversion. Restored the 1 MeV Lockwood regression case, from [@DouglasHouser], [@melekderman], [@massimolarsen], and [@ilhamv]
- **Tally scoring.** Tallies now respect particle-type filters and use the incident state for interaction filters. Track-length tallies use the correct species’ cross sections, count short electron tracks, and score only inside the requested mesh and time window, from [@melekderman] and [@ilhamv]
- **GPU transport.** Fixed all-zero tallies with the default `separate` state storage and corrected GPU memory allocation sizes. GPU particles now undergo weight windows and roulette before their first step, as on CPU, from [@braxtoncuneo]
- **GPU compatibility.** Fixed GPU dispatch and proton capture compilation, and a HIP incompatibility in proton condensed interactions, from [@braxtoncuneo]
- **Progress reporting.** Corrected the run progress counter, from [@massimolarsen]

## [0.15.3] - 2026-09-27

### Fixed

- Correct Zenodo release metadata and update software authors in `CITATION.cff`, from [@melekderman] and [@ilhamv]

### Added

- Include `cffconvert` in the development dependencies for release citation validation, from [@ilhamv]

## [0.15.2] - 2026-08-15

### Fixed

- Anticipate empty census-based tallies in batch runs for correct tally recombination, from [@ilhamv]
- Prevent independent runs with different problem sizes from sharing mutable problem-dependent Numba types, and preserve Python-managed `__pycache__` directories during startup, from [@ilhamv]

### Added

- Add `rebuild_numba_support.py` and the `-r`/`--rebuild` developer option for regenerating Numba support (mcdc_get, mcdc_set, numba_types.py) after object model changes, from [@ilhamv]

### Changed

- Generate shared Numba support independently of simulation preparation and create problem-dependent dtypes locally through pure factories, from [@ilhamv]
- Organize example documentation under the User Guide and contribution documentation under the Developer Guide, from [@ilhamv]

## [0.15.1] - 2026-08-12

### Fixed

- Prevent unbounded dependency resolution from selecting incompatible releases that break MC/DC by adding explicit upper bounds for all build, runtime, documentation, and development dependencies, from [@ilhamv]

### Added

- Add a dedicated CARRE project page, from [@ilhamv]
- Add the release policy and checklist, from [@ilhamv]
- Add the one-sentence-per-line convention for documentation source, from [@ilhamv]

### Changed

- Hide flyout in Read the Docs, from [@ilhamv]

## [0.15.0] - 2026-08-11

### Added

- Add `NeutronMultigroupData` and hybrid neutron multigroup transport with material-local physical energy grids and energy-representation policies, together with the `Material.multigroup()` convenience interface, from [@ilhamv]
- Add manually triggered unit and serial regression compatibility testing for Python 3.11, 3.12, and 3.14 while retaining Python 3.13 for automatic testing, from [@ilhamv]
- Add PEP 561-compatible inline type information and strict Pyright checks for the public Python API, from [@ilhamv]

### Changed

- **Breaking:** Unify native and neutron multigroup materials under one non-polymorphic `Material` and runtime layout, replacing `MaterialMG` and the separate native and multigroup material structures, from [@ilhamv]
- Group transport techniques under `simulation.technique`, from [@ilhamv]
- **Breaking:** Encapsulate MC/DC model building and execution within an explicit `mcdc.Simulation` instance, replacing the global simulation state and interface from [@ilhamv]
- Modernize and reorganize the documentation around distinct user, API reference, theory, project, and developer paths; adopt the PyData Sphinx Theme; and expand the architecture and extension guidance from [@ilhamv]
- Move model-specific finalization into simulation compilation and reserve runtime preparation for framework-level packing and execution setup from [@ilhamv]
- Move regression tests from the custom `run.py` harness to pytest-based collection and reporting from [@massimolarsen]
- **Breaking:** Require Python 3.11 or newer and designate Python 3.13 as the primary automatic test version, from [@ilhamv]
- Run Black and Pyright with Python 3.14 while keeping Black output compatible with every supported Python version, from [@ilhamv]
- Adopt a three-month seasonal cycle for minor releases while continuing to publish patch releases as needed, from [@ilhamv]

### Removed

- Remove the legacy `install.sh` installation helper, from [@ilhamv]

## [0.14.2] - 2026-07-15

### Fixed

- Fix 2D-vector setter writes nothing (- instead of =) from [@steps-re]
- Fix delayed neutrons are never sampled (transport/physics/neutron/native.py, fission()) from [@steps-re]
- Fix delayed emission time uses β instead of λ (transport/physics/neutron/native.py, fission())from [@steps-re]
- Fix swapped transverse-basis branches (transport/distribution.py, sample_direction()) from [@steps-re]
- Fix divide-by-zero for a -z reference (transport/distribution.py, sample_white_direction()) from [@steps-re]
- Fix tally polar_reference corrupted (object_/tally.py) from [@steps-re]

### Added

- Add layered documentation philosophy
- Tally spatial filter and scoring upgrades from [@massimolarsen] and [@ilhamv]
  - Add partial current scores
  - Add cell-filtered (and surface-cell-combo) support for current scores
  - Improved checks and error messages in tally-building user interface

### Changed

- Unit test upgrades
  - Combined `object_` and `transport` unit test for more efficient fixture reuse from [@massimolarsen]
  - Replace bare assert np.isclose with proper np.testing.assert_allclose from [@steps-re]

## [0.14.1] - 2026-07-04

### Fixed

- Documentation and packaging metadata fixes

## [0.14.0] - 2026-07-04

### Added

- CHANGELOG.md
- Data library generator upgrade from [@melekderman]
  - Electron data based on EPRDATA14 ACE-format
  - Improved organization for multi-particle data

### Changed

- **Breaking:** Redesigned the tabulated data infrastructure from [@ilhamv] and [@melekderman].
  - Added support for histogram, linear, semilog-x, semilog-y, and log-log interpolation
  - Added optional auxiliary arrays for helper data (e.g., CDFs in distributions)
  - Expanded use throughout distributions and reactions
- Unit test upgrade from [@massimolarsen]
  - Migrated from partial use of pytest to a fully pytest-based test suite
- Documentation updates
  - `mcdc.Source` documentation from [@ilhamv]
- Minor README and pull request template updates
- GitHub workflow for automatically marking stale issues
- Update CITATION.cff
- Automatic version updates on README, Sphinx docs, and pyproject. Version checker on CITATION

### Fixed

- Docker compatibility issue from [@melekderman]

## [0.13.0] - 2026-06-12

This release marks the final development phase under CEMeNT and the beginning of development under CARRE. A significant refactor was completed to improve ease of use, maintainability, and extensibility, restructuring the codebase to support future features and capabilities.

Major refactoring included:

- implementation of `code_factory`, which generates Numba- and GPU-compatible data structures from Python class objects; and
- reorganization of functions into a module-based architecture with well-defined interfaces.

GPU support is currently being updated to match the refactored architecture. The pre-refactor implementation, available in the `cement` branch, retains full GPU support. Complete GPU support for the refactored codebase (including both AMD and NVIDIA GPUs) is targeted for v0.15.0 or v0.16.0.

### Added

- `code_factory` from [@ilhamv]
- ACEtk-based data library generator from [@ilhamv]
- Multi-particle transport and physics model interfaces from [@ilhamv]
- ACE-based continuous-energy neutron physics from [@ilhamv]
- Element data library for electron transport from [@melekderman]
- Single-scattering electron transport from [@melekderman]
- Axis-aligned torus surfaces from [@Talen-Ayers]
- General cylinder surface from [@melekderman]
- Axis-aligned cone surfaces from [@melekderman]
- Docker support from [@melekderman]
- Pull request and issue templates from [@nglaser3]
- Unit tests for distribution sampling from [@massimolarsen]

### Changed

- Redesigned weight window implementation from [@nglaser3]
- Numba-optimized visualizer from [@gunnarrl]
- Documentation updates from [@melekderman]

### Removed

The following features were temporarily removed during the refactor:

- Domain decomposition
- iQMC
- UQ
- Compressed sensing
- Branchless collision
- Derivative Source Method
- Initial Condition bank

The pre-refactor implementation remains available in the `cement` branch as a reference for these features. They will be reintroduced incrementally in future releases.

### Fixed

- Multi-table distribution table selection sampling from [@melekderman]

[Unreleased]: https://github.com/mcdc-project/mcdc/tree/patch
[0.16.2]: https://github.com/mcdc-project/mcdc/releases/tag/v0.16.2
[0.16.1]: https://github.com/mcdc-project/mcdc/releases/tag/v0.16.1
[0.16.0]: https://github.com/mcdc-project/mcdc/releases/tag/v0.16.0
[0.15.3]: https://github.com/mcdc-project/mcdc/releases/tag/v0.15.3
[0.15.2]: https://github.com/mcdc-project/mcdc/releases/tag/v0.15.2
[0.15.1]: https://github.com/mcdc-project/mcdc/releases/tag/v0.15.1
[0.15.0]: https://github.com/mcdc-project/mcdc/releases/tag/v0.15.0
[0.14.2]: https://github.com/mcdc-project/mcdc/releases/tag/v0.14.2
[0.14.1]: https://github.com/mcdc-project/mcdc/releases/tag/v0.14.1
[0.14.0]: https://github.com/mcdc-project/mcdc/releases/tag/v0.14.0
[0.13.0]: https://github.com/mcdc-project/mcdc/releases/tag/v0.13.0
[@ilhamv]: https://github.com/ilhamv
[@melekderman]: https://github.com/melekderman
[@massimolarsen]: https://github.com/massimolarsen
[@nglaser3]: https://github.com/nglaser3
[@gunnarrl]: https://github.com/gunnarrl
[@Talen-Ayers]: https://github.com/Talen-Ayers
[@steps-re]: https://github.com/steps-re
[@braxtoncuneo]: https://github.com/braxtoncuneo
[@ethan-lame]: https://github.com/ethan-lame
[@DouglasHouser]: https://github.com/DouglasHouser
[@hansenkyle]: https://github.com/hansenkyle
