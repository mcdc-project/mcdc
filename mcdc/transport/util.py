import math
import numpy as np

import numba as nb
from numba import njit
from typing import Sequence

from mcdc.transport.linalg import make_direction_basis

from mcdc.constant import (
    PARTICLE_ANY,
    PARTICLE_TYPE_NAME_PAIRS,
    INTERPOLATION_HISTOGRAM,
    INTERPOLATION_LINEAR,
    INTERPOLATION_SEMILOGX,
    INTERPOLATION_SEMILOGY,
)


@njit
def particle_name(particle_type):
    """Return the name of a particle type."""
    for code, name in PARTICLE_TYPE_NAME_PAIRS:
        if particle_type == code:
            return name
    if particle_type == PARTICLE_ANY:
        return "any particle"
    return f"unknown particle type {particle_type}"


@njit
def find_bin_with_rules(value, grid, epsilon, go_lower):
    """
    Return the bin index i for which grid[i] <= value < grid[i+1], with optional
    epsilon tolerance and tie-breaking toward the lower/upper bin.

    Parameters
    ----------
    value : float
        Query point.
    grid : Sequence[float]
        Monotonically increasing bin edges of length N_grid = N_bin + 1.
    epsilon : float
        Tolerance to treat values as being exactly on a grid edge if
        |value - grid[k]| <= epsilon.
    go_lower : bool
        Tie-breaking rule when value is at/within epsilon of a grid edge:
          - True  -> tie to the lower/left bin
          - False -> tie to the upper/right bin

    Edge behavior (with epsilon)
    ----------------------------
    - Interior edges (grid[k], 0<k<N_grid-1):
        * go_lower=True  -> bin k-1
        * go_lower=False -> bin k
    - First edge (grid[0]):
        * If inside or exactly at grid[0] within epsilon:
            - go_lower=True  -> -1 (treat as outside left)
            - go_lower=False -> 0  (first bin)
    - Last edge (grid[-1]):
        * If exactly at/within epsilon:
            - go_lower=True  -> last bin (N_bin-1)
            - go_lower=False -> -1 (outside right)
    - Beyond first/last edge by more than epsilon: return -1.

    Notes
    -----
    - With epsilon=0 and go_lower=True, this reduces to the standard
      left-closed/right-open binning (grid[i] <= value < grid[i+1]).
    - Scalar-only implementation (no NumPy required).
    """
    n = len(grid)

    # Fast reject beyond tolerance band
    if value < grid[0] - epsilon or value > grid[-1] + epsilon:
        return -1

    # Base binary search (strict left-closed / right-open, no epsilon)
    low, high = 0, n - 1  # search over edge indices
    if value < grid[0] or value >= grid[-1]:
        base = -1
    else:
        while high - low > 1:
            mid = (low + high) // 2
            if value < grid[mid]:
                high = mid
            else:
                low = mid
        base = low  # provisional bin: [grid[low], grid[low+1])

    # Tie-breaking near edges (epsilon band)
    if base == -1:
        # Near first edge?
        if abs(value - grid[0]) <= epsilon:
            return -1 if go_lower else 0
        # Near last edge?
        if abs(value - grid[-1]) <= epsilon:
            return (n - 2) if go_lower else -1
        return -1

    idx = base

    # Check left edge of this bin
    if abs(value - grid[idx]) <= epsilon:
        if idx == 0:
            return -1 if go_lower else 0
        return (idx - 1) if go_lower else idx

    # Check right edge of this bin
    right_edge = grid[idx + 1]
    if abs(value - right_edge) <= epsilon:
        if idx + 1 == n - 1:  # last grid point
            return (n - 2) if go_lower else -1
        return idx if go_lower else (idx + 1)

    # Strict interior
    return idx


@njit
def searchsorted_right(grid, value):
    """
    Return the index of the first element of `grid` greater than `value`, or
    len(grid) if there is none: np.searchsorted(grid, value, side="right")
    for a sorted `grid`.

    NumPy's version does not compile for AMD GPUs (Numba's HIP target).
    """
    if len(grid) == 0 or grid[-1] <= value:
        return len(grid)
    # Ties go to the upper bin, so a value equal to grid[k] gives k + 1
    tolerance = 0.0
    go_lower = False
    return find_bin_with_rules(value, grid, tolerance, go_lower) + 1


@njit
def find_bin(value, grid):
    tolerance = 0.0
    go_lower = True
    return find_bin_with_rules(value, grid, tolerance, go_lower)


@njit
def find_bin_with_tolerance(value, grid, tolerance):
    go_lower = True
    return find_bin_with_rules(value, grid, tolerance, go_lower)


# ======================================================================================
# Interpolation
# ======================================================================================


# INT = 1: histogram
@njit
def histogram_interpolation(x, x1, x2, y1, y2):
    return y1


# INT = 2: linear-linear
@njit
def linear_interpolation(x, x1, x2, y1, y2):
    return y1 + (x - x1) * (y2 - y1) / (x2 - x1)


# INT = 3: linear-log / semilogx
# linear in log(x), linear in y
@njit
def semilogx_interpolation(x, x1, x2, y1, y2):
    return y1 + (math.log(x) - math.log(x1)) * (y2 - y1) / (math.log(x2) - math.log(x1))


# INT = 4: log-linear / semilogy
# linear in x, linear in log(y)
@njit
def semilogy_interpolation(x, x1, x2, y1, y2):
    return y1 * (y2 / y1) ** ((x - x1) / (x2 - x1))


# INT = 5: log-log
# linear in log(x), linear in log(y)
@njit
def log_interpolation(x, x1, x2, y1, y2):
    m = math.log(y2 / y1) / math.log(x2 / x1)
    return y1 * (x / x1) ** m


@njit
def interpolate(x, x0, x1, y0, y1, law):
    """Evaluate one segment using its interpolation law."""
    if law == INTERPOLATION_HISTOGRAM or x0 == x1:
        return histogram_interpolation(x, x0, x1, y0, y1)
    if law == INTERPOLATION_LINEAR:
        return linear_interpolation(x, x0, x1, y0, y1)
    if law == INTERPOLATION_SEMILOGX:
        return semilogx_interpolation(x, x0, x1, y0, y1)
    if law == INTERPOLATION_SEMILOGY:
        return semilogy_interpolation(x, x0, x1, y0, y1)
    return log_interpolation(x, x0, x1, y0, y1)


@njit
def integrate_segment(x, x0, x1, y0, y1, law):
    """Integrate an interpolated density from x0 to x within one segment."""
    width = x - x0
    if law == INTERPOLATION_HISTOGRAM:
        return y0 * width
    if law == INTERPOLATION_LINEAR:
        return width * (y0 + 0.5 * (y1 - y0) * width / (x1 - x0))
    if law == INTERPOLATION_SEMILOGX:
        slope = (y1 - y0) / math.log(x1 / x0)
        return y0 * width + slope * (x * math.log(x / x0) - width)
    if law == INTERPOLATION_SEMILOGY:
        slope = math.log(y1 / y0) / (x1 - x0)
        if abs(slope * width) < 1.0e-12:
            return y0 * width
        return y0 * math.expm1(slope * width) / slope
    power = math.log(y1 / y0) / math.log(x1 / x0) + 1.0
    if abs(power) < 1.0e-12:
        return y0 * x0 * math.log(x / x0)
    return y0 * x0 * math.expm1(power * math.log(x / x0)) / power


# ======================================================================================
# Angle conversion utilities
# ======================================================================================


@njit
def calculate_angles(particle_container, polar_reference):
    """
    Calculate particle mu and azimuthal angle from given reference vector

    Parameters
    ----------
    particle_container : ndarray
      Container holding the particle.
    polar_reference : ndarray
      3D polar reference vector

    Returns
    -------
    mu : float
      Mu of particle relative to reference vector
    azimuthal : float
      Azimuthal angle of particle relative to reference vector
    """
    particle = particle_container[0]
    ux = particle["ux"]
    uy = particle["uy"]
    uz = particle["uz"]

    px = polar_reference[0]
    py = polar_reference[1]
    pz = polar_reference[2]

    mu = ux * px + uy * py + uz * pz

    # Make azimuthal direction basis for the polar reference
    u1x, u1y, u1z, u2x, u2y, u2z = make_direction_basis(px, py, pz)

    # Particle vector in terms of u1 and u2 (dot products)
    rel_ux = ux * u1x + uy * u1y + uz * u1z
    rel_uy = ux * u2x + uy * u2y + uz * u2z

    azimuthal = math.atan2(rel_uy, rel_ux)

    return mu, azimuthal


# ======================================================================================
# Framework utilities
# ======================================================================================


@njit
def atomic_add(array, idx, value):
    """
    For GPU support, update the atomic_add implementation in
    mcdc/code_factory/gpu/transport/util.py as well.
    """
    result = array[idx]
    array[idx] += value
    return result


@njit
def local_array(shape, dtype):
    """
    For GPU support, update the local_array implementation in
    mcdc/code_factory/gpu/transport/util.py as well.
    """
    return np.zeros(shape, dtype=dtype)


def access_simulation(program):
    """
    For GPU support, update access_simulation_gpu_overload in
    mcdc/code_factory/gpu/program_builder.py as well.
    """
    return program


@nb.extending.overload(access_simulation, target="cpu")
def access_simulation_cpu_overload(program):
    def impl(program):
        return program

    return impl
