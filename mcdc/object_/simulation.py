from __future__ import annotations
from typing import TYPE_CHECKING, Annotated, Literal

if TYPE_CHECKING:
    from matplotlib.typing import ColorType

    from mcdc.object_.cell import Cell, Region
    from mcdc.object_.electron_reaction import ElectronReactionBase
    from mcdc.object_.element import Element
    from mcdc.object_.material import Material
    from mcdc.object_.neutron_reaction import NeutronReactionBase
    from mcdc.object_.nuclide import Nuclide
    from mcdc.object_.photon_reaction import PhotonReactionBase
    from mcdc.object_.proton_reaction import ProtonReactionBase
    from mcdc.object_.secondary_product import SecondaryProduct
    from mcdc.object_.source import Source
    from mcdc.object_.surface import Surface
    from mcdc.object_.tally import Tally
    from mcdc.object_.transport_model_data import NeutronMultigroupData

####

import math
import os
from collections.abc import Mapping, Sequence
from os import PathLike, fspath

import numpy as np
from mpi4py import MPI
from numpy import float64, int64
from numpy.typing import NDArray

####
from mcdc.constant import (
    PARTICLE_ELECTRON,
    PARTICLE_NEUTRON,
    PARTICLE_PHOTON,
    PARTICLE_PROTON,
    PARTICLE_TYPE_BY_NAME,
)
from mcdc.object_.base import MCDCBase
from mcdc.object_.data import DataBase
from mcdc.object_.distribution import DistributionBase
from mcdc.object_.gpu_tools import GPUMeta
from mcdc.object_.mesh import MeshBase
from mcdc.object_.particle import ParticleBank
from mcdc.object_.settings import Settings
from mcdc.object_.technique import Technique
from mcdc.object_.util import is_element_symbol
from mcdc.object_.universe import Lattice, Universe
from mcdc.print_ import print_error, print_msg

# ======================================================================================
# Simulation
# ======================================================================================


class Simulation(MCDCBase):
    """The complete model and configuration for one MC/DC calculation.

    Parameters
    ----------
    name : str, optional
        User-facing simulation name.

    Notes
    -----
    Geometry, sources, and tallies are supplied with :meth:`set_model`,
    :meth:`set_sources`, and :meth:`set_tallies`. :meth:`compile` walks the
    resulting object graph, assigns IDs, and finalizes object-local and
    model-wide state before conversion to the packed arrays consumed by
    :mod:`mcdc.transport`.

    MC/DC uses one active simulation context per Python process. A model-object
    instance belongs to one simulation, although it may be referenced multiple
    times within that model. Construct independent object graphs and use
    separate processes for concurrent simulations.

    Each simulation owns its execution settings. Access them through
    ``simulation.settings`` by assigning values such as
    :attr:`settings.N_particle <mcdc.Simulation.settings.N_particle>` or by
    calling configuration methods such as
    :meth:`settings.set_eigenmode <mcdc.Simulation.settings.set_eigenmode>`.

    Transport techniques are grouped under ``simulation.technique`` and are
    configured through callable members such as
    ``simulation.technique.implicit_capture()`` and
    ``simulation.technique.weight_windows(...)``.

    Examples
    --------
    Configure commonly adjusted settings:

    >>> import mcdc
    >>> simulation = mcdc.Simulation(name="Slab")
    >>> simulation.settings.N_particle = 10_000
    >>> simulation.settings.N_batch = 20
    >>> simulation.settings.rng_seed = 12345
    >>> simulation.settings.output_name = "slab"
    """

    # MC/DC framework metadata
    label = "simulation"
    non_numba = [
        "_next_compile_ID",
        "_next_sub_ID",
        "_shared_objects",
        "compiled",
        "regions",
        "root_universe",
        "bank_active",
        "bank_census",
        "bank_source",
        "bank_future",
        "version",
        "git_commit",
        "git_commit_time",
    ]
    _next_compile_ID: int = 1  # Non-Numba
    _next_sub_ID: dict[tuple[int, int], int]  # Non-Numba
    # Canonical stateless objects prevent duplicate records during compilation.
    _shared_objects: dict[type, MCDCBase]  # Non-Numba

    # Basic parameters
    name: str
    compiled: bool  # Non-Numba

    # Physics
    data: list[DataBase]
    distributions: list[DistributionBase]
    neutron_reactions: list[NeutronReactionBase]
    electron_reactions: list[ElectronReactionBase]
    proton_reactions: list[ProtonReactionBase]
    photon_reactions: list[PhotonReactionBase]
    nuclides: list[Nuclide]
    elements: list[Element]
    materials: list[Material]
    neutron_multigroup_data: list[NeutronMultigroupData]
    sources: list[Source]
    source_cdf: NDArray[float64]
    secondary_products: list[SecondaryProduct]

    # Geometry
    surfaces: list[Surface]
    regions: list[Region]  # Non-Numba
    cells: list[Cell]
    universes: list[Universe]
    root_universe: Universe  # Non-Numba
    lattices: list[Lattice]
    meshes: list[MeshBase]

    # Tallies
    tallies: list[Tally]

    # Settings
    settings: Settings

    # Techniques
    technique: Technique

    # Particle banks
    bank_active: ParticleBank  # Non-Numba
    bank_census: ParticleBank  # Non-Numba
    bank_source: ParticleBank  # Non-Numba
    bank_future: ParticleBank  # Non-Numba

    # Simulation indices
    idx_work: int
    idx_cycle: int
    idx_census: int
    idx_batch: int

    # Tally statistics
    N_tally_sample: int
    history_based_statistics: bool

    # k-eigenvalue globals
    k_eff: float
    k_cycle: NDArray[float64]
    k_avg: float
    k_sdv: float
    k_avg_running: float
    k_sdv_running: float
    #
    n_avg: float
    n_sdv: float
    n_max: float
    #
    C_avg: float
    C_sdv: float
    C_max: float
    #
    eigenvalue_tally_nuSigmaF: Annotated[NDArray[float64], (1,)]
    eigenvalue_tally_n: Annotated[NDArray[float64], (1,)]
    eigenvalue_tally_C: Annotated[NDArray[float64], (1,)]
    #
    gyration_radius: NDArray[float64]
    #
    cycle_active: bool

    # MPI parameters
    mpi_size: int
    mpi_rank: int
    mpi_master: bool
    mpi_work_start: int
    mpi_work_size: int
    mpi_work_size_total: int
    mpi_work_iter: Annotated[NDArray[int64], (1,)]

    # Runtimes
    runtime_total: float
    runtime_preparation: float
    runtime_data_loading: float
    runtime_simulation: float
    runtime_output: float
    runtime_bank_management: float

    # Performance metrics
    effective_variance: float

    # GPU metadata
    gpu_mode: bool
    gpu_meta: GPUMeta
    source_seed: int

    # Software identity recorded in the output
    version: str  # Non-Numba
    git_commit: str  # Non-Numba
    git_commit_time: str  # Non-Numba

    def __init__(self, name: str = "") -> None:
        from mcdc import __version__

        self.compiled = False

        self.name = name or "(Unnamed simulation)"
        self.root_universe = Universe("Root Universe")

        # Initialize with empty model objects
        self._reset_model()

        # Also empty sources and tallies
        self.sources = []
        self.source_cdf = np.zeros(1)
        self.tallies = []

        # ==============================================================================
        # Simulation settings and techniques
        # ==============================================================================

        self.settings = Settings()

        self.technique = Technique()

        # ==============================================================================
        # Particle banks
        # ==============================================================================

        self.bank_active = ParticleBank(tag="active")
        self.bank_census = ParticleBank(tag="census")
        self.bank_source = ParticleBank(tag="source")
        self.bank_future = ParticleBank(tag="future")

        # ==============================================================================
        # Simulation variables and parameters
        # ==============================================================================

        # Simulation indices
        self.idx_work = 0
        self.idx_cycle = 0
        self.idx_census = 0
        self.idx_batch = 0

        # Tally statistics
        self.N_tally_sample = 0
        self.history_based_statistics = False

        # Eigenvalue simulation
        self.k_eff = 0.0
        self.k_cycle = np.ones(1)
        self.k_avg = 0.0
        self.k_sdv = 0.0
        self.k_avg_running = 0.0
        self.k_sdv_running = 0.0
        #
        self.n_avg = 0.0  # Neutron density
        self.n_sdv = 0.0
        self.n_max = 0.0
        #
        self.C_avg = 0.0  # Precursor density
        self.C_sdv = 0.0
        self.C_max = 0.0
        #
        self.eigenvalue_tally_nuSigmaF = np.zeros(1)
        self.eigenvalue_tally_n = np.zeros(1)
        self.eigenvalue_tally_C = np.zeros(1)
        #
        self.gyration_radius = np.zeros(1)
        #
        self.cycle_active = False

        # MPI parameters
        self.mpi_size = MPI.COMM_WORLD.Get_size()
        self.mpi_rank = MPI.COMM_WORLD.Get_rank()
        self.mpi_master = self.mpi_rank == 0
        self.mpi_work_start = 0
        self.mpi_work_size = 0
        self.mpi_work_size_total = 0
        self.mpi_work_iter = np.zeros(1, dtype=int64)

        # Runtimes
        self.runtime_total = 0.0
        self.runtime_preparation = 0.0
        self.runtime_data_loading = 0.0
        self.runtime_simulation = 0.0
        self.runtime_output = 0.0
        self.runtime_bank_management = 0.0

        # Performance metrics
        self.effective_variance = 0.0

        # GPU metadata
        self.gpu_mode = False
        self.gpu_meta = GPUMeta()
        self.source_seed = 0

        # Software identity recorded in the output
        self.version = __version__
        self.git_commit = "unknown"
        self.git_commit_time = "unknown"

    def _reset_model(self) -> None:
        # Registration state
        self._next_sub_ID = {}
        self._shared_objects = {}

        # Physics
        self.data = []
        self.distributions = []
        self.neutron_reactions = []
        self.electron_reactions = []
        self.proton_reactions = []
        self.photon_reactions = []
        self.secondary_products = []
        self.nuclides = []
        self.elements = []
        self.materials = []
        self.neutron_multigroup_data = []

        # Geometry
        self.surfaces = []
        self.regions = []
        self.cells = []
        self.universes = []
        self.lattices = []
        self.meshes = []

    def _finalize_compilation(self) -> None:
        """Finalize model-wide state after object discovery.

        Object-specific compilation hooks register dependencies and derive
        fields owned by one object. This method handles relationships and
        invariants that require the complete simulation, before the model is
        packed into the runtime representation. Any runtime-visible object
        created here must be compiled explicitly because recursive discovery
        has already completed.
        """
        from mcdc.object_.material import (
            set_elements_from_nuclides,
            set_nuclides_from_elements,
            update_fissionable_from_nuclides,
            update_radiation_length_from_nuclides,
        )
        from mcdc.config import target
        from mcdc.object_.surface import static_surfaces_coincident
        from mcdc.object_.tally import TallySurfaceCrossing

        settings = self.settings

        chunks = settings.tally_reduction_chunks
        if isinstance(chunks, bool) or chunks < 1:
            print_error("tally_reduction_chunks must be a positive integer.")

        if (
            settings.neutron_transport.prioritize_low_energy
            or settings.proton_transport.prioritize_low_energy
            or settings.photon_transport.prioritize_low_energy
        ):
            print_error(
                "prioritize_low_energy is currently supported only for electron transport."
            )

        self._activate_source_transport()

        # Check that specified weight windows will actually trigger
        active_ww = lambda pname: getattr(
            self.technique, f"{pname}_weight_windows"
        ).active
        active_particle = lambda pname: getattr(settings, f"{pname}_transport").active
        for pname in PARTICLE_TYPE_BY_NAME:
            if active_ww(pname) and not active_particle(pname):
                print_error(
                    "Weight windows have been specified for particle type: "
                    f"{pname}, however {pname} transport is not active."
                )

        self.gpu_mode = target == "gpu"

        # Select standard multigroup or hybrid neutron transport.
        materials_have_native_composition = any(
            material.nuclide_composition or material.element_composition
            for material in self.materials
        )
        materials_have_multigroup = bool(self.materials) and all(
            material.has_neutron_multigroup for material in self.materials
        )
        multigroup_grids_are_identical = False
        if materials_have_multigroup:
            shared_grid = self.materials[0].neutron_multigroup.energy_grid
            multigroup_grids_are_identical = all(
                np.array_equal(material.neutron_multigroup.energy_grid, shared_grid)
                for material in self.materials[1:]
            )

        self.settings.neutron_multigroup.hybrid = not (
            not materials_have_native_composition
            and materials_have_multigroup
            and multigroup_grids_are_identical
        )

        # Require physical energy boundaries wherever energy selects local groups.
        if self.settings.neutron_multigroup.hybrid:
            for material in self.materials:
                model = material.neutron_multigroup
                if model.G > 0 and not np.any(model.energy_grid):
                    print_error(
                        "Hybrid neutron multigroup transport requires an explicit "
                        "energy_grid for every multigroup material."
                    )

        # Validate neutron source coordinates for standard multigroup transport
        else:
            G = self.materials[0].neutron_multigroup.G
            for source in self.sources:
                if source.particle_type != PARTICLE_NEUTRON:
                    continue

                if source.mono_energetic:
                    source_energies = np.array([source.energy])
                elif source.discrete_energy:
                    source_energies = source.energy_pmf.discrete_value
                else:
                    print_error(
                        "Standard neutron multigroup transport requires neutron "
                        "sources to use a scalar energy or discrete_energy "
                        "group-coordinate distribution."
                    )

                if not np.all(np.isfinite(source_energies)) or not np.all(
                    source_energies == np.floor(source_energies)
                ):
                    print_error(
                        "Standard neutron multigroup source energies must be finite, "
                        "integer-valued group coordinates."
                    )
                if np.any(source_energies < 0) or np.any(source_energies >= G):
                    print_error(
                        "Standard neutron multigroup source energies must satisfy "
                        f"0 <= energy < G (G={G})."
                    )

        # Stop after the latest tally time, respecting the user's earlier limit.
        latest_tally_time = max(
            (tally.time[-1] for tally in self.tallies), default=np.inf
        )
        if latest_tally_time < settings.time_boundary:
            if np.isfinite(settings.time_boundary):
                print_msg(
                    f"Adjusted time_boundary from {settings.time_boundary} s to "
                    f"{latest_tally_time} s to match the latest tally time."
                )
            settings.time_boundary = latest_tally_time

        # A cell-filtered current tally must also score crossings of surfaces
        # coincident with the cell's boundary, as neighboring cells may define them.
        for tally in self.tallies:
            if not isinstance(tally, TallySurfaceCrossing):
                continue
            if not tally.cell_filtered or tally.surface_filtered:
                continue
            for boundary_surface in tally.cell.surfaces:
                for surface in self.surfaces:
                    if not static_surfaces_coincident(boundary_surface, surface):
                        continue
                    if tally not in surface.surface_crossing_tallies:
                        surface.surface_crossing_tallies.append(tally)

        # Complete native-material compositions for the transported particles
        for material in self.materials:
            if settings.neutron_transport.active or settings.proton_transport.active:
                set_nuclides_from_elements(material, self)
            if material.nuclide_composition:
                set_elements_from_nuclides(material, self)

        # Verify every required data file exists before loading any of them
        self._check_data_files()

        # Load the physics data required by the completed material model
        if (
            (settings.neutron_transport.active and self.nuclides)
            or (settings.proton_transport.active and self.nuclides)
            or (settings.electron_transport.active and self.elements)
            or (settings.photon_transport.active and self.elements)
        ):
            print_msg("")

        time_data_loading_start = MPI.Wtime()

        if settings.neutron_transport.active:
            N_nuclide = len(self.nuclides)
            for index, nuclide in enumerate(self.nuclides, start=1):
                file_name = f"neutron-{nuclide.name}-{nuclide.temperature}K.h5"
                print_msg(f" Loading neutron data [{index}/{N_nuclide}]: {file_name}")
                nuclide.set_neutron_data(self)
        if settings.proton_transport.active:
            N_nuclide = len(self.nuclides)
            for index, nuclide in enumerate(self.nuclides, start=1):
                file_name = f"proton-{nuclide.name}.h5"
                print_msg(f" Loading proton data [{index}/{N_nuclide}]: {file_name}")
                nuclide.set_proton_data(self)
            for material in self.materials:
                update_radiation_length_from_nuclides(material)

        if settings.photon_transport.active:
            N_element = len(self.elements)
            for index, element in enumerate(self.elements, start=1):
                file_name = f"photon-{element.name}.h5"
                print_msg(f" Loading photon data [{index}/{N_element}]: {file_name}")
                element.set_photon_data(self)

        if settings.electron_transport.active:
            N_element = len(self.elements)
            for index, element in enumerate(self.elements, start=1):
                file_name = f"{element.name}.h5"
                print_msg(f" Loading electron data [{index}/{N_element}]: {file_name}")
                element.set_electron_data(self)

        if settings.neutron_transport.active:
            for material in self.materials:
                update_fissionable_from_nuclides(material)

        self.runtime_data_loading = MPI.Wtime() - time_data_loading_start

        # Resolve tally filters and shapes that require the complete model
        for tally in self.tallies:
            tally._resolve_energy_filter(self)

        if settings.use_census_based_tally:
            for tally in self.tallies:
                tally._use_census_based_tally(settings.census_tally_frequency, self)

        # Normalize source-selection probabilities across the complete source set
        source_probability = sum(source.probability for source in self.sources)
        self.source_cdf = np.zeros(len(self.sources) + 1)
        for i, source in enumerate(self.sources):
            source.probability /= source_probability
            self.source_cdf[i + 1] = self.source_cdf[i] + source.probability
        if self.sources:
            # Ensure that roundoff cannot leave a gap at the upper CDF boundary.
            self.source_cdf[-1] = 1.0

        # Derive particle-bank capacities from settings and the MPI decomposition
        N_work = math.ceil(settings.N_particle / self.mpi_size)
        N_census = settings.N_census

        if settings.neutron_eigenvalue_mode or N_census == 1:
            settings.future_bank_buffer_ratio = 0.0
        if not settings.neutron_eigenvalue_mode and N_census == 1:
            settings.census_bank_buffer_ratio = 0.0
            settings.source_bank_buffer_ratio = 0.0

        self.bank_active.size[0] = settings.active_bank_buffer
        self.bank_census.size[0] = int(settings.census_bank_buffer_ratio * N_work)
        self.bank_source.size[0] = int(settings.source_bank_buffer_ratio * N_work)
        self.bank_future.size[0] = int(settings.future_bank_buffer_ratio * N_work)

        # Initialize run state derived from the compiled settings
        self.N_tally_sample = 0
        self.history_based_statistics = (
            not settings.neutron_eigenvalue_mode
            and settings.N_batch == 1
            and not settings.use_census_based_tally
        )
        self.k_eff = settings.k_init
        self.cycle_active = (
            not settings.neutron_eigenvalue_mode or settings.N_inactive == 0
        )
        if settings.neutron_eigenvalue_mode:
            self.k_cycle = np.zeros(settings.N_cycle)
            self.gyration_radius = np.zeros(settings.N_cycle)

    # ==================================================================================
    # Simulation object setters
    # ==================================================================================

    def set_model(self, cells: Sequence[Cell]) -> None:
        """Set the root cells that define a complete model (geometry and materials) of
        the simulation.

        Pass only cells that belong directly to the root universe. Do not include
        cells nested inside subuniverses; they are discovered automatically during
        model traversal as long as they are reachable through the root cells.

        Parameters
        ----------
        cells : sequence of Cell
            Cells to place in the root universe.

        Examples
        --------
        Attach previously constructed cells:

        >>> simulation.set_model([fuel_cell, moderator_cell])
        """
        self.root_universe.cells = list(cells)
        self.compiled = False

    def set_sources(self, sources: Sequence[Source]) -> None:
        """Set particle sources for the simulation.

        Parameters
        ----------
        sources : sequence of Source
            Particle sources to sample during transport.

        Examples
        --------
        Attach previously constructed sources:

        >>> simulation.set_sources([volume_source, boundary_source])
        """
        self.sources = list(sources)
        self.compiled = False

    def set_tallies(self, tallies: Sequence[Tally]) -> None:
        """Set requested tallies for the simulation.

        Parameters
        ----------
        tallies : sequence of Tally
            Tallies to score during transport.

        Examples
        --------
        Attach previously constructed tallies:

        >>> simulation.set_tallies([flux_tally, current_tally])
        """
        self.tallies = list(tallies)
        self.compiled = False

    # ==================================================================================
    # Operations
    # ==================================================================================

    def _activate_source_transport(self):
        """Enable source species before resolving projectile-dependent material data."""
        for source in self.sources:
            if source.particle_type == PARTICLE_NEUTRON:
                self.settings.neutron_transport.active = True
            elif source.particle_type == PARTICLE_ELECTRON:
                self.settings.electron_transport.active = True
            elif source.particle_type == PARTICLE_PROTON:
                self.settings.proton_transport.active = True
            elif source.particle_type == PARTICLE_PHOTON:
                self.settings.photon_transport.active = True

    def _check_data_files(self) -> None:
        """Report every data-library file the active transport models cannot find.

        Mirrors the loading loops in :meth:`_finalize_compilation`: neutron and
        proton data are per nuclide, photon and electron data are per element.
        All missing files are reported together, before any file is read.
        """
        settings = self.settings
        directory = os.getenv("MCDC_LIB")

        # Each entry is (file names that would satisfy it, display label)
        required = []
        for nuclide in self.nuclides:
            if settings.neutron_transport.active:
                required.append(
                    ([f"neutron-{nuclide.name}-{nuclide.temperature}K.h5"], "")
                )
            if settings.proton_transport.active:
                # The legacy proton layout is accepted until it is retired
                required.append(
                    (
                        [
                            f"proton-{nuclide.name}.h5",
                            f"{nuclide.name}-{nuclide.temperature}K.h5",
                        ],
                        "",
                    )
                )
        for element in self.elements:
            hint = (
                ""
                if is_element_symbol(element.name)
                else " (not a standard element symbol; custom elements need their own file)"
            )
            if settings.photon_transport.active:
                required.append(([f"photon-{element.name}.h5"], hint))
            if settings.electron_transport.active:
                required.append(([f"electron-{element.name}.h5"], hint))

        # Multigroup-only models read no library, so MCDC_LIB is optional there
        if not required:
            return
        if not directory or not os.path.isdir(directory):
            print_error(
                f"MCDC_LIB must name the data-library directory (MCDC_LIB={directory!r})."
            )

        missing = [
            f"{' or '.join(names)}{hint}"
            for names, hint in required
            if not any(os.path.isfile(os.path.join(directory, n)) for n in names)
        ]
        if missing:
            print_error(
                f"Missing data files in MCDC_LIB={directory!r}:\n"
                + "\n".join(f"  - {entry}" for entry in missing)
            )

    def _validate_run_settings(self) -> None:
        settings = self.settings

        # Censuses split histories; GPU closeout aggregates them.
        # Both require batch samples for fixed-source uncertainty estimates.
        if (
            not settings.neutron_eigenvalue_mode
            and settings.N_census > 1
            and settings.N_batch < 2
        ):
            print_error(
                "Time-census transport requires N_batch >= 2; "
                "history-based single-batch statistics are not supported."
            )
        if (
            not settings.neutron_eigenvalue_mode
            and self.gpu_mode
            and settings.N_batch < 2
        ):
            print_error(
                "GPU-mode fixed-source transport requires N_batch >= 2; "
                "history-based single-batch statistics are not supported."
            )

    def compile(self) -> None:
        """Compile and finalize the Python model into a simulation snapshot.

        A globally unique ``compile_ID`` identifies the snapshot. Command-line overrides
        are applied before any derived state is resolved. Every embedded or registered
        :class:`~mcdc.object_.base.MCDCBase` reached during compilation records that ID.
        Object-local hooks discover and prepare their dependencies, then model-wide
        finalization resolves state that requires the complete simulation.
        """
        from mcdc.config import override_settings
        from mcdc.code_factory.python_objects_compiler import compile_simulation

        self.compile_ID = type(self)._next_compile_ID
        type(self)._next_compile_ID += 1

        override_settings(self)
        self._activate_source_transport()

        compile_simulation(self)
        self.compiled = True

    def visualize_model(
        self,
        vis_plane: Literal["xy", "xz", "yz", "yx", "zx", "zy"],
        x: float | Sequence[float],
        y: float | Sequence[float],
        z: float | Sequence[float],
        pixels: Sequence[int],
        colors: Mapping[Material, ColorType] | None,
        time: Sequence[float] | NDArray[float64],
        save_as: str | PathLike[str] | None,
    ) -> None:
        """Render a two-dimensional material map of the compiled model.

        The model is compiled first when necessary.

        Parameters
        ----------
        vis_plane : {"xy", "xz", "yz", "yx", "zx", "zy"}
            Coordinate plane to render. Its order sets the horizontal and
            vertical axes.
        x, y, z : float or sequence of 2 float
            Slice position for the axis normal to ``vis_plane``, or plotting
            range for an axis contained in the plane, in cm.
        pixels : sequence of 2 int
            Number of pixels along the two plotted axes.
        colors : dict of Material to color or None
            Optional material-color mapping. Matplotlib color specifications
            are accepted.
        time : sequence of float
            Geometry snapshot times in seconds.
        save_as : str or path-like or None
            Output file name. If omitted, display the rendered image.

        Examples
        --------
        Render an x-z slice of the model:

        >>> simulation.visualize_model(
        ...     vis_plane="xz",
        ...     x=[0.0, 1.0],
        ...     y=0.0,
        ...     z=[-0.5, 0.5],
        ...     pixels=(100, 100),
        ...     colors=None,
        ...     time=[0.0],
        ...     save_as="slab",
        ... )
        """
        if not self.compiled:
            self.compile()

        from mcdc.visualize import visualize_model

        if not np.isscalar(x):
            x = tuple(x)
        if not np.isscalar(y):
            y = tuple(y)
        if not np.isscalar(z):
            z = tuple(z)
        pixels = tuple(pixels)
        time = tuple(time)
        if save_as is not None:
            save_as = fspath(save_as)

        visualize_model(self, vis_plane, x, y, z, pixels, colors, time, save_as)

    def run(self) -> None:
        """Compile when needed, execute transport, and write output.

        Examples
        --------
        Run a fully configured simulation:

        >>> simulation.run()
        """
        if not self.compiled:
            self.compile()
        self._validate_run_settings()

        from mcdc.main import run_simulation

        run_simulation(self)
        self.compiled = False

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name={self.name!r}, "
            f"compiled={self.compiled}, "
            f"compile_ID={self.compile_ID})"
        )
