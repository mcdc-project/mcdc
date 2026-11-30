import math

# ======================================================================================
# Mathematical and numerical constants
# ======================================================================================

PI = math.pi
PI_HALF = PI / 2.0
PI_SQRT = math.sqrt(PI)

TINY = 1e-10
INF = 1e10
PROBABILITY_TOLERANCE = 1.0e-6


# ======================================================================================
# Physics and nuclear data
# ======================================================================================

# Physical constants
LIGHT_SPEED = 2.99792458e10  # cm/s
NEUTRON_MASS = 939.565413e6  # eV/c^2
ELECTRON_MASS = 510.99895069e3  # eV/c^2
PROTON_MASS = 938.27208943e6  # eV/c^2
BOLTZMANN_K = 8.61733326e-5  # eV/K
AVOGADRO_BARN_CM = 0.602214076  # N_A * 1e-24 [atoms/mol * cm^2/barn]
NEUTRON_MASS_AMU = 1.00866491595  # Neutron mass in u; converts neutron-relative atomic weight ratios to u
# Physics thresholds
ELECTRON_CUTOFF_ENERGY = 100  # eV
PHOTON_CUTOFF_ENERGY = 1  # eV
# Softer bremsstrahlung photons deposit locally: below the outer-shell binding
# energies the photoatomic data have almost no absorption, so a few-eV photon
# would stream through any solid instead of being absorbed within nanometres.
BREMSSTRAHLUNG_PHOTON_CUTOFF_ENERGY = 1.0e3  # eV
PROTON_CUTOFF_ENERGY = 250000  # eV
MU_CUTOFF = 0.999999
THERMAL_THRESHOLD_FACTOR = 400

# ==============
# Particle types
# ==============
#
PARTICLE_NEUTRON = 0
PARTICLE_ELECTRON = 1
PARTICLE_PROTON = 2
PARTICLE_PHOTON = 3
#
# Positrons are created only by pair production, follow the electron physics
# and settings, and annihilate at the end of their track. They have no
# user-facing name: tallies, weight windows and settings for electrons cover them.
# [TODO: Decide on better positron management]
PARTICLE_POSITRON = 4
#
PARTICLE_ANY = 100
#
# Type helpers
PARTICLE_TYPE_BY_NAME = {
    "neutron": PARTICLE_NEUTRON,
    "electron": PARTICLE_ELECTRON,
    "proton": PARTICLE_PROTON,
    "photon": PARTICLE_PHOTON,
}
PARTICLE_TYPE_NAME_PAIRS = tuple(
    (code, name) for name, code in PARTICLE_TYPE_BY_NAME.items()
)

# ========================================
# Neutron multigroup energy representation
# ========================================
#
NEUTRON_MULTIGROUP_ENERGY_MIDPOINT = 0
NEUTRON_MULTIGROUP_ENERGY_MIDPOINT_LOG = 1
NEUTRON_MULTIGROUP_ENERGY_UNIFORM = 2
NEUTRON_MULTIGROUP_ENERGY_UNIFORM_LOG = 3
#
# Type helpers
NEUTRON_MULTIGROUP_ENERGY_TYPE_BY_NAME = {
    "midpoint": NEUTRON_MULTIGROUP_ENERGY_MIDPOINT,
    "log_midpoint": NEUTRON_MULTIGROUP_ENERGY_MIDPOINT_LOG,
    "uniform": NEUTRON_MULTIGROUP_ENERGY_UNIFORM,
    "log_uniform": NEUTRON_MULTIGROUP_ENERGY_UNIFORM_LOG,
}

# Neutron reactions
NEUTRON_REACTION_TOTAL = 0
NEUTRON_REACTION_ELASTIC_SCATTERING = 1
NEUTRON_REACTION_CAPTURE = 2
NEUTRON_REACTION_INELASTIC_SCATTERING = 3
NEUTRON_REACTION_FISSION = 4
NEUTRON_REACTION_FISSION_PROMPT = 5
NEUTRON_REACTION_FISSION_DELAYED = 6

# Electron reactions
ELECTRON_REACTION_TOTAL = 100
ELECTRON_REACTION_ELASTIC_SCATTERING = 101
ELECTRON_REACTION_IONIZATION = 102
ELECTRON_REACTION_BREMSSTRAHLUNG = 103
ELECTRON_REACTION_EXCITATION = 104

# Proton reactions
PROTON_REACTION_TOTAL = 200
PROTON_REACTION_ELASTIC_SCATTERING = 201
PROTON_REACTION_CAPTURE = 202
PROTON_REACTION_INELASTIC_SCATTERING = 203

# Photon reactions
PHOTON_REACTION_TOTAL = 300
PHOTON_REACTION_COHERENT_SCATTERING = 301
PHOTON_REACTION_INCOHERENT_SCATTERING = 302
PHOTON_REACTION_PHOTOELECTRIC = 303
PHOTON_REACTION_PAIR_PRODUCTION = 304

# Data representations
DATA_NONE = 0
DATA_TABLE = 1
DATA_POLYNOMIAL = 2

# ==================
# Interpolation laws
# ==================
#
INTERPOLATION_HISTOGRAM = 1
INTERPOLATION_LINEAR = 2
INTERPOLATION_SEMILOGX = 3
INTERPOLATION_SEMILOGY = 4
INTERPOLATION_LOG = 5
#
# Type helpers
INTERPOLATION_TYPE_BY_NAME = {
    "histogram": INTERPOLATION_HISTOGRAM,
    "linear": INTERPOLATION_LINEAR,
    "semilog-x": INTERPOLATION_SEMILOGX,
    "semilog-y": INTERPOLATION_SEMILOGY,
    "log": INTERPOLATION_LOG,
}
INTERPOLATION_TYPE_NAME_PAIRS = tuple(
    (code, name) for name, code in INTERPOLATION_TYPE_BY_NAME.items()
)

# Probability distributions
DISTRIBUTION_NONE = 0
DISTRIBUTION_ISOTROPIC = 1
DISTRIBUTION_TABLE = 2
DISTRIBUTION_MULTITABLE = 3
DISTRIBUTION_LEVEL_SCATTERING = 4
DISTRIBUTION_EVAPORATION = 5
DISTRIBUTION_MAXWELLIAN = 6
DISTRIBUTION_KALBACH_MANN = 7
DISTRIBUTION_TABLE_ENERGY_ANGLE = 8
DISTRIBUTION_N_BODY = 9
DISTRIBUTION_MIXTURE = 10

# ================
# Reference frames
# ================
#
REFERENCE_FRAME_LAB = 0
REFERENCE_FRAME_COM = 1
#
# Type helpers
REFERENCE_FRAME_TYPE_BY_NAME = {
    "LAB": REFERENCE_FRAME_LAB,
    "COM": REFERENCE_FRAME_COM,
}
REFERENCE_FRAME_DISPLAY_NAME_BY_TYPE = {
    REFERENCE_FRAME_LAB: "Laboratory",
    REFERENCE_FRAME_COM: "Center of mass",
}


# ======================================================================================
# Geometry
# ======================================================================================

# Axes
AXIS_X = 0
AXIS_Y = 1
AXIS_Z = 2
AXIS_T = 3

# Mesh types
MESH_UNIFORM = 0
MESH_STRUCTURED = 1

# ===================
# Boundary conditions
# ===================
#
BC_NONE = 0
BC_VACUUM = 1
BC_REFLECTIVE = 2
#
# Type helpers
BC_TYPE_BY_NAME = {
    "none": BC_NONE,
    "vacuum": BC_VACUUM,
    "reflective": BC_REFLECTIVE,
}
BC_TYPE_NAME_PAIRS = tuple((code, name) for name, code in BC_TYPE_BY_NAME.items())

# Cell fills
FILL_MATERIAL = 0
FILL_UNIVERSE = 1
FILL_LATTICE = 2
FILL_NONE = 3

# Universe
UNIVERSE_ROOT = 0

# Surface types
SURFACE_PLANE_X = 1
SURFACE_PLANE_Y = 2
SURFACE_PLANE_Z = 3
SURFACE_PLANE = 4
SURFACE_CYLINDER_X = 5
SURFACE_CYLINDER_Y = 6
SURFACE_CYLINDER_Z = 7
SURFACE_CYLINDER = 8
SURFACE_CONE_X = 9
SURFACE_CONE_Y = 10
SURFACE_CONE_Z = 11
SURFACE_CONE = 12
SURFACE_SPHERE = 13
SURFACE_QUADRIC = 14
SURFACE_TORUS_X = 15
SURFACE_TORUS_Y = 16
SURFACE_TORUS_Z = 17
SURFACE_TORUS = 18

# Boolean operators
BOOL_AND = -1
BOOL_OR = -2
BOOL_NOT = -3


# ======================================================================================
# Transport
# ======================================================================================

# Events are bit flags and may be combined with bitwise operations.
#   - NONE represents an empty event mask.
#   - LOST and TIME_BOUNDARY are exclusive.
#   - Collision and geometry crossing are mutually exclusive.
#   - Time census may accompany collision or geometry crossing.
EVENT_NONE = 0
EVENT_LOST = 1 << 0
EVENT_TIME_BOUNDARY = 1 << 1
EVENT_COLLISION = 1 << 2
EVENT_GEOMETRY_CROSSING = 1 << 3
EVENT_TIME_CENSUS = 1 << 4

# Coincidence tolerances
COINCIDENCE_TOLERANCE = TINY
COINCIDENCE_TOLERANCE_DIRECTION = 1e-5
COINCIDENCE_TOLERANCE_ENERGY = 1e-5
COINCIDENCE_TOLERANCE_TIME = TINY * 1e-2

# ======================================================================================
# Tallies
# ======================================================================================

# Tally types
TALLY_SURFACE_CROSSING = 0
TALLY_INTERACTION = 1
TALLY_TRACKLENGTH = 2

# ============
# Tally scores
# ============
#
# Track-length scores
SCORE_FLUX = 0
SCORE_DENSITY = 1
SCORE_COLLISION = 2
SCORE_CAPTURE = 3
SCORE_FISSION = 4
#
# Surface-crossing scores
SCORE_CURRENT_NET = 100
SCORE_CURRENT_IN = 101
SCORE_CURRENT_OUT = 102
#
# Interaction scores
SCORE_ENERGY_DEPOSITION = 200
#
# Type helpers
TRACKLENGTH_SCORE_TYPE_BY_NAME = {
    "flux": SCORE_FLUX,
    "density": SCORE_DENSITY,
    "collision": SCORE_COLLISION,
    "capture": SCORE_CAPTURE,
    "fission": SCORE_FISSION,
}
SURFACE_CROSSING_SCORE_TYPE_BY_NAME = {
    "current-net": SCORE_CURRENT_NET,
    "current-in": SCORE_CURRENT_IN,
    "current-out": SCORE_CURRENT_OUT,
}
INTERACTION_SCORE_TYPE_BY_NAME = {"energy_deposition": SCORE_ENERGY_DEPOSITION}
SCORE_TYPE_BY_NAME = (
    TRACKLENGTH_SCORE_TYPE_BY_NAME
    | SURFACE_CROSSING_SCORE_TYPE_BY_NAME
    | INTERACTION_SCORE_TYPE_BY_NAME
)
SCORE_TYPE_NAME_PAIRS = tuple((code, name) for name, code in SCORE_TYPE_BY_NAME.items())
#
# Supported scores by tally type
SUPPORTED_SCORES_TRACKLENGTH = set(TRACKLENGTH_SCORE_TYPE_BY_NAME)
SUPPORTED_SCORES_SURFACE_CROSSING = set(SURFACE_CROSSING_SCORE_TYPE_BY_NAME)
SUPPORTED_SCORES_INTERACTION = set(INTERACTION_SCORE_TYPE_BY_NAME)
SUPPORTED_SCORES = set(SCORE_TYPE_BY_NAME)


# ======================================================================================
# Techniques and diagnostics
# ======================================================================================

# =====================
# Gyration-radius types
# =====================
#
GYRATION_RADIUS_ALL = 0
GYRATION_RADIUS_INFINITE_X = 1
GYRATION_RADIUS_INFINITE_Y = 2
GYRATION_RADIUS_INFINITE_Z = 3
GYRATION_RADIUS_ONLY_X = 4
GYRATION_RADIUS_ONLY_Y = 5
GYRATION_RADIUS_ONLY_Z = 6
#
# Type helpers
GYRATION_RADIUS_TYPE_BY_NAME = {
    "all": GYRATION_RADIUS_ALL,
    "infinite-x": GYRATION_RADIUS_INFINITE_X,
    "infinite-y": GYRATION_RADIUS_INFINITE_Y,
    "infinite-z": GYRATION_RADIUS_INFINITE_Z,
    "only-x": GYRATION_RADIUS_ONLY_X,
    "only-y": GYRATION_RADIUS_ONLY_Y,
    "only-z": GYRATION_RADIUS_ONLY_Z,
}

# Population-control types are currently unused.
PCT_NONE = 0
PCT_COMBING = 1
PCT_COMBING_WEIGHT = 2
PCT_SPLITTING_ROULETTE = 3
PCT_SPLITTING_ROULETTE_WEIGHT = 4

# Weight-window methods are currently unused.
WW_USER = 0
WW_PREVIOUS = 1

# Weight-window modifications are currently unused.
WW_MIN = 0
WW_WOLLABER = 1


# ======================================================================================
# GPU settings
# ======================================================================================

# ==============
# GPU strategies
# ==============
#
GPU_STRATEGY_SIMPLE_ASYNC = 0
GPU_STRATEGY_ASYNC = 0
GPU_STRATEGY_EVENT = 1
#
# Type helpers
GPU_STRATEGY_TYPE_BY_NAME = {
    "async": GPU_STRATEGY_ASYNC,
    "event": GPU_STRATEGY_EVENT,
}

# GPU asynchronous-operation types
GPU_ASYNC_SIMPLE = 0

# =================
# GPU storage types
# =================
#
GPU_STORAGE_SEPARATE = 0
GPU_STORAGE_MANAGED = 1
GPU_STORAGE_UNITED = 2
#
# Type helpers
GPU_STORAGE_TYPE_BY_NAME = {
    "separate": GPU_STORAGE_SEPARATE,
    "managed": GPU_STORAGE_MANAGED,
    "united": GPU_STORAGE_UNITED,
}
