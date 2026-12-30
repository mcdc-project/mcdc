# MC/DC: Monte Carlo Dynamic Code

![MC/DC logo](https://raw.githubusercontent.com/mcdc-project/mcdc/main/assets/mcdc-logo.svg)

[![Unit Tests](https://github.com/mcdc-project/mcdc/actions/workflows/unit_test.yml/badge.svg)](https://github.com/mcdc-project/mcdc/actions/workflows/unit_test.yml)
[![Regression Tests](https://github.com/mcdc-project/mcdc/actions/workflows/regression_test.yml/badge.svg)](https://github.com/mcdc-project/mcdc/actions/workflows/regression_test.yml)
[![Docker Build, Test, and Publish](https://github.com/mcdc-project/mcdc/actions/workflows/docker.yml/badge.svg)](https://github.com/mcdc-project/mcdc/actions/workflows/docker.yml)
[![Coverage Status](https://coveralls.io/repos/github/mcdc-project/mcdc/badge.svg?branch=dev)](https://coveralls.io/github/mcdc-project/mcdc?branch=dev)
[![Documentation Build](https://github.com/mcdc-project/mcdc/actions/workflows/docs_test.yml/badge.svg)](https://mcdc.readthedocs.io/)
[![PyPI](https://img.shields.io/pypi/v/mcdc.svg)](https://pypi.org/project/mcdc/)
[![MC/DC DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10576604.svg)](https://doi.org/10.5281/zenodo.10576604)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)

MC/DC is an open-source, Python-based Monte Carlo radiation transport code that combines rapid methods development with scalable, high-performance execution on modern computing systems.
Originally initiated by the Center for Exascale Monte Carlo Neutron Transport ([CEMeNT](https://cement-psaap.github.io/)), MC/DC development is now led by the Center for Advancing the Radiation Resilience of Electronics ([CARRE](https://carre-psaapiv.org/)).

## Features

- Neutron, photon, electron, and proton transport. Supported multi-particle simulations include photon–electron showers.
- Time-dependent, steady-state, and eigenvalue simulations
- Multiple physics models for hybrid transport, spanning continuous-energy and multigroup treatments as well as discrete and condensed interactions
- Distributed-memory parallel execution with MPI
- Machine-portable Python implementation accelerated by Numba JIT compilation
- Extensible architecture for prototyping new transport methods

## Installation

MC/DC requires Python 3.11 or newer.

Install the latest stable release from PyPI:

```bash
pip install mcdc
```

For development installation and additional options, see the [Installation Guide](https://mcdc.readthedocs.io/en/dev/user_guide/getting_started/installation.html).

Official transport data are provided in the [MC/DC Data Library](https://doi.org/10.5281/zenodo.24672290).
The data are prepared using the [MC/DC data library generators](tools/data_library_generator/).

## Documentation

Complete documentation is available on [Read the Docs](https://mcdc.readthedocs.io/), including:

- [User Guide](https://mcdc.readthedocs.io/en/dev/user_guide/index.html)
- [Getting Started](https://mcdc.readthedocs.io/en/dev/user_guide/getting_started/index.html)
- [API Reference](https://mcdc.readthedocs.io/en/dev/reference/python_api/index.html)
- [Developer Guide](https://mcdc.readthedocs.io/en/dev/developer_guide/index.html)
- [Contributing](https://mcdc.readthedocs.io/en/dev/developer_guide/contributing/index.html)

## Citing

Please cite the Zenodo DOI for the [MC/DC version you used](https://zenodo.org/search?q=parent.id:10576604&sort=version&f=allversions:true).
For general references to MC/DC, use the [DOI for all versions](https://doi.org/10.5281/zenodo.10576604).

If you need a peer-reviewed reference, [Morgan et al. (2024)](https://doi.org/10.21105/joss.06415) describe MC/DC v0.9.1 and its neutron transport capabilities.

## Reporting Bugs and Issues

To report bugs, request features, or ask questions, please open a [GitHub Issue](https://github.com/mcdc-project/mcdc/issues).
