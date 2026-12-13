import numpy as np
import pytest

import mcdc
import mcdc.object_.simulation as simulation_module

from mcdc.object_.base import MCDCBase, MCDCObject
from mcdc.object_.data import DataPolynomial, DataTable
from mcdc.object_.element import Element
from mcdc.object_.transport_model_data import NeutronMultigroupData
from mcdc.object_.technique import Technique
from mcdc.object_.nuclide import Nuclide
from mcdc.object_.universe import Universe


class ObjectOwner(Universe):
    child: DataPolynomial
    children: list[DataPolynomial]
    ignored: DataPolynomial

    non_numba = ["ignored"]

    def __init__(self, child, children, ignored):
        super().__init__()
        self.child = child
        self.children = children
        self.ignored = ignored


class EmbeddedConfiguration(MCDCBase):
    label = "embedded_configuration"

    def __init__(self):
        self.member = None


def test_simulation_reserves_zero_group_mg_as_id_zero():
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell()])

    assert isinstance(simulation.technique, Technique)

    simulation.compile()

    assert len(simulation.neutron_multigroup_data) == 1
    assert isinstance(simulation.neutron_multigroup_data[0], NeutronMultigroupData)
    assert simulation.neutron_multigroup_data[0].ID == 0
    assert simulation.neutron_multigroup_data[0].G == 0
    assert simulation.neutron_multigroup_data[0].compile_ID == simulation.compile_ID


def test_simulation_derives_hybrid_for_local_multigroup_grids():
    material_a = mcdc.Material.multigroup(capture=[0.1], energy_grid=[1.0, 2.0])
    material_b = mcdc.Material.multigroup(capture=[0.2], energy_grid=[2.0, 3.0])
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell(fill=material_a), mcdc.Cell(fill=material_b)])

    simulation.compile()

    assert simulation.settings.neutron_multigroup.hybrid


@pytest.mark.parametrize("explicit_grid", [False, True])
def test_simulation_derives_standard_multigroup_for_shared_grid(
    explicit_grid, prepare_simulation
):
    kwargs = {"energy_grid": [1.0, 2.0]} if explicit_grid else {}
    material_a = mcdc.Material.multigroup(capture=[0.1], **kwargs)
    material_b = mcdc.Material.multigroup(capture=[0.2], **kwargs)

    simulation_container, _ = prepare_simulation(
        cells=[mcdc.Cell(fill=material_a), mcdc.Cell(fill=material_b)]
    )

    simulation = simulation_container[0]
    assert not simulation["settings"]["neutron_multigroup"]["hybrid"]


def test_hybrid_multigroup_requires_explicit_energy_grids(capsys):
    material_default = mcdc.Material.multigroup(capture=[0.1])
    material_explicit = mcdc.Material.multigroup(capture=[0.2], energy_grid=[2.0, 3.0])
    simulation = mcdc.Simulation()
    simulation.set_model(
        [mcdc.Cell(fill=material_default), mcdc.Cell(fill=material_explicit)]
    )

    with pytest.raises(SystemExit):
        simulation.compile()

    assert "requires an explicit energy_grid" in capsys.readouterr().out


@pytest.mark.parametrize(
    "source",
    [
        mcdc.Source(energy=1),
        mcdc.Source(energy=1.0),
        mcdc.Source(discrete_energy=([0, 1], [0.25, 0.75])),
    ],
)
def test_standard_multigroup_accepts_integer_group_coordinates(source):
    material = mcdc.Material.multigroup(capture=[0.1, 0.2])
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell(fill=material)])
    simulation.set_sources([source])

    simulation.compile()

    assert not simulation.settings.neutron_multigroup.hybrid


@pytest.mark.parametrize(
    "source, expected_message",
    [
        (
            mcdc.Source(energy=0.5),
            "must be finite, integer-valued group coordinates",
        ),
        (
            mcdc.Source(discrete_energy=([0, 1.5], [0.25, 0.75])),
            "must be finite, integer-valued group coordinates",
        ),
        (
            mcdc.Source(energy=np.nan),
            "must be finite, integer-valued group coordinates",
        ),
        (
            mcdc.Source(energy=-1),
            "must satisfy 0 <= energy < G",
        ),
        (
            mcdc.Source(energy=2),
            "must satisfy 0 <= energy < G",
        ),
        (
            mcdc.Source(energy=([0.0, 1.0], [1.0, 1.0])),
            "requires neutron sources to use a scalar energy or discrete_energy",
        ),
        (
            mcdc.Source(
                direction=[0.0, 0.0, 1.0],
                polar_cosine=([0.0, 1.0], [1.0, 1.0]),
                energy_at_polar_cosine=[1.0, 2.0],
            ),
            "requires neutron sources to use a scalar energy or discrete_energy",
        ),
    ],
)
def test_standard_multigroup_rejects_invalid_source_energy(
    source,
    expected_message,
    capsys,
):
    material = mcdc.Material.multigroup(capture=[0.1, 0.2])
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell(fill=material)])
    simulation.set_sources([source])

    with pytest.raises(SystemExit):
        simulation.compile()

    assert expected_message in capsys.readouterr().out


def test_standard_neutron_multigroup_does_not_validate_electron_source_energy():
    material = mcdc.Material.multigroup(capture=[0.1, 0.2])
    source = mcdc.Source(
        particle_type="electron",
        energy=([1.0e3, 2.0e3], [1.0, 1.0]),
    )
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell(fill=material)])
    simulation.set_sources([source])

    simulation.compile()

    assert not simulation.settings.neutron_multigroup.hybrid


def test_native_only_simulation_remains_hybrid(monkeypatch):
    # Isolate mode finalization from native data-library loading.
    def compile_nuclide(nuclide, simulation):
        nuclide.fissionable = False
        nuclide.element.atomic_number = 1
        MCDCObject._compile_into_simulation(nuclide.element, simulation)
        return MCDCObject._compile_into_simulation(nuclide, simulation)

    monkeypatch.setattr(Nuclide, "_compile_into_simulation", compile_nuclide)
    monkeypatch.setattr(Nuclide, "set_neutron_data", lambda self, simulation: None)
    material = mcdc.Material(number_density={"H1": 0.1})
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell(fill=material)])

    simulation.compile()

    assert simulation.settings.neutron_multigroup.hybrid


def test_native_nuclide_data_loading_is_reported(monkeypatch, capsys, tmp_path):
    # Loaders are mocked, but the files must exist to pass the pre-load check
    monkeypatch.setenv("MCDC_LIB", str(tmp_path))
    (tmp_path / "neutron-H1-293.6K.h5").touch()
    (tmp_path / "proton-H1.h5").touch()

    def compile_nuclide(nuclide, simulation):
        nuclide.fissionable = False
        nuclide.mass_number = 1
        nuclide.radiation_length = 1.0
        nuclide.element.atomic_number = 1
        MCDCObject._compile_into_simulation(nuclide.element, simulation)
        return MCDCObject._compile_into_simulation(nuclide, simulation)

    monkeypatch.setattr(Nuclide, "_compile_into_simulation", compile_nuclide)
    monkeypatch.setattr(Nuclide, "set_neutron_data", lambda self, simulation: None)
    monkeypatch.setattr(Nuclide, "set_proton_data", lambda self, simulation: None)

    material = mcdc.Material(number_density={"H1": 0.1}, temperature=293.6)
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell(fill=material)])
    simulation.set_sources(
        [
            mcdc.Source(particle_type="neutron", energy=1.0),
            mcdc.Source(particle_type="proton", energy=1.0),
        ]
    )
    times = iter([10.0, 12.5])
    monkeypatch.setattr(simulation_module.MPI, "Wtime", lambda: next(times))

    simulation.compile()

    output = capsys.readouterr().out
    assert "\n Loading neutron data [1/1]" in output
    assert "Loading neutron data [1/1]: neutron-H1-293.6K.h5" in output
    assert "Loading proton data [1/1]: proton-H1.h5" in output
    assert simulation.runtime_data_loading == 2.5


def test_native_element_data_loading_is_reported(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("MCDC_LIB", str(tmp_path))
    (tmp_path / "electron-H.h5").touch()

    def compile_element(element, simulation):
        element.atomic_number = 1
        return MCDCObject._compile_into_simulation(element, simulation)

    monkeypatch.setattr(Element, "_compile_into_simulation", compile_element)
    monkeypatch.setattr(Element, "set_electron_data", lambda self, simulation: None)

    material = mcdc.Material(number_density={"H": 0.1})
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell(fill=material)])
    simulation.set_sources([mcdc.Source(particle_type="electron", energy=1.0)])

    simulation.compile()

    assert "Loading electron data [1/1]: H.h5" in capsys.readouterr().out


def test_native_photon_element_data_loading_is_reported(monkeypatch, capsys, tmp_path):
    """The photon arm of element data loading, matching the electron case above.

    The per-particle cases in this file are hand-written rather than
    parametrised, so a new species gets no coverage here until it is added. This
    is the test that catches a missing ``label``, a bad ``sub_type``, or an
    ``Annotated`` shape the Numba layer generator cannot pack -- with a clear
    message, rather than as confusing numbers in a physics test.
    """

    monkeypatch.setenv("MCDC_LIB", str(tmp_path))
    (tmp_path / "photon-H.h5").touch()

    def compile_element(element, simulation):
        element.atomic_number = 1
        return MCDCObject._compile_into_simulation(element, simulation)

    monkeypatch.setattr(Element, "_compile_into_simulation", compile_element)
    monkeypatch.setattr(Element, "set_photon_data", lambda self, simulation: None)

    material = mcdc.Material(number_density={"H": 0.1})
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell(fill=material)])
    simulation.set_sources([mcdc.Source(particle_type="photon", energy=1.0)])

    simulation.compile()

    assert "Loading photon data [1/1]: photon-H.h5" in capsys.readouterr().out


@pytest.fixture
def data_library(monkeypatch, tmp_path):
    """An empty MCDC_LIB whose files tests create, with data loaders mocked out."""
    monkeypatch.setenv("MCDC_LIB", str(tmp_path))

    def fake_proton_data(self, simulation):
        self.radiation_length = 1.0  # Needed by the material mixture length

    monkeypatch.setattr(Nuclide, "set_neutron_data", lambda self, simulation: None)
    monkeypatch.setattr(Nuclide, "set_proton_data", fake_proton_data)
    monkeypatch.setattr(Element, "set_photon_data", lambda self, simulation: None)
    monkeypatch.setattr(Element, "set_electron_data", lambda self, simulation: None)
    return tmp_path


def compile_material(material, particle_type):
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell(fill=material)])
    simulation.set_sources([mcdc.Source(particle_type=particle_type, energy=1.0)])
    simulation.compile()
    return simulation


@pytest.mark.parametrize("particle_type", ["neutron", "proton"])
def test_unknown_element_name_is_rejected_for_nuclear_transport(
    data_library, particle_type, capsys
):
    material = mcdc.Material(number_density={"not-a-material": 1e22})

    with pytest.raises(SystemExit):
        compile_material(material, particle_type)

    assert "No natural isotopic abundance data" in capsys.readouterr().out


def test_proton_transport_expands_elements_into_nuclides(data_library):
    (data_library / "proton-Al27.h5").touch()
    material = mcdc.Material(number_density={"Al": 0.06})

    simulation = compile_material(material, "proton")

    assert [nuclide.name for nuclide in simulation.nuclides] == ["Al27"]
    assert material.nuclide_densities == pytest.approx([0.06])


def test_missing_nuclide_files_are_reported_together(data_library, capsys):
    material = mcdc.Material(number_density={"U235": 0.1, "H1": 0.2})

    with pytest.raises(SystemExit):
        compile_material(material, "neutron")

    output = capsys.readouterr().out
    assert "neutron-U235-293.6K.h5" in output
    assert "neutron-H1-293.6K.h5" in output


def test_missing_proton_file_names_both_accepted_layouts(data_library, capsys):
    material = mcdc.Material(number_density={"Al27": 0.06})

    with pytest.raises(SystemExit):
        compile_material(material, "proton")

    assert "proton-Al27.h5 or Al27-293.6K.h5" in capsys.readouterr().out


def test_legacy_proton_file_satisfies_the_file_check(data_library):
    (data_library / "Al27-293.6K.h5").touch()
    material = mcdc.Material(number_density={"Al27": 0.06})

    simulation = compile_material(material, "proton")

    assert [nuclide.name for nuclide in simulation.nuclides] == ["Al27"]


def test_unset_library_is_reported(data_library, monkeypatch, capsys):
    monkeypatch.delenv("MCDC_LIB")
    material = mcdc.Material(number_density={"H1": 0.1})

    with pytest.raises(SystemExit):
        compile_material(material, "neutron")

    assert "MCDC_LIB must name the data-library directory" in capsys.readouterr().out


def test_missing_custom_element_file_is_reported(data_library, capsys):
    material = mcdc.Material(number_density={"Xq": 0.1})

    with pytest.raises(SystemExit):
        compile_material(material, "photon")

    output = capsys.readouterr().out
    assert "photon-Xq.h5" in output
    assert "not a standard element symbol" in output


def test_custom_element_with_a_data_file_compiles(data_library):
    (data_library / "photon-Xq.h5").touch()
    material = mcdc.Material(number_density={"Xq": 0.1})

    simulation = compile_material(material, "photon")

    assert [element.name for element in simulation.elements] == ["Xq"]


def test_local_multigroup_grids_pack_hybrid(prepare_simulation):
    material_a = mcdc.Material.multigroup(capture=[0.1], energy_grid=[1.0, 2.0])
    material_b = mcdc.Material.multigroup(capture=[0.2], energy_grid=[2.0, 3.0])

    simulation_container, _ = prepare_simulation(
        cells=[mcdc.Cell(fill=material_a), mcdc.Cell(fill=material_b)]
    )

    simulation = simulation_container[0]
    assert simulation["settings"]["neutron_multigroup"]["hybrid"]


def test_mcdc_object_compiles_object_members_and_lists():
    child = DataPolynomial(np.array([1.0]))
    children = [
        DataPolynomial(np.array([2.0])),
        DataPolynomial(np.array([3.0])),
    ]
    ignored = DataPolynomial(np.array([4.0]))
    simulation = mcdc.Simulation()
    simulation.root_universe = ObjectOwner(child, children, ignored)
    simulation.root_universe.cells = [mcdc.Cell()]

    simulation.compile()

    assert simulation.data[1:] == [child, *children]
    assert ignored.compile_ID == 0


def test_polymorphic_sub_ids_are_sequential_and_reset():
    simulation = mcdc.Simulation()
    simulation.compile_ID = 1

    first_polynomial = DataPolynomial(np.array([1.0]))
    table = DataTable(np.array([0.0, 1.0]), np.array([1.0, 2.0]), 1)
    second_polynomial = DataPolynomial(np.array([2.0]))

    for data in [first_polynomial, table, second_polynomial]:
        data._compile_into_simulation(simulation)

    assert [data.ID for data in simulation.data] == [0, 1, 2]
    assert first_polynomial.sub_ID == 0
    assert table.sub_ID == 0
    assert second_polynomial.sub_ID == 1

    simulation._reset_model()
    simulation.compile_ID = 2
    second_polynomial._compile_into_simulation(simulation)

    assert second_polynomial.ID == 0
    assert second_polynomial.sub_ID == 0


def test_simulation_compiles_objects_owned_by_embedded_configuration():
    mesh = mcdc.MeshUniform()
    weight_windows = np.ones((3,))
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell()])
    simulation.technique.weight_windows(weight_windows, mesh=mesh)
    simulation.set_sources([mcdc.Source()])
    simulation.compile()

    assert simulation.meshes == [mesh]
    assert simulation.technique.compile_ID == simulation.compile_ID
    assert (
        simulation.technique.neutron_weight_windows.compile_ID == simulation.compile_ID
    )


def test_simulation_weight_windows_for_non_transported_particle_type():
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell()])
    weight_windows = np.ones((3,))
    simulation.technique.weight_windows(weight_windows, particle_type="electron")
    simulation.set_sources([mcdc.Source(particle_type="neutron")])
    with pytest.raises(SystemExit):
        simulation.compile()


def test_embedded_compile_id_prevents_cycles_and_supports_recompilation():
    configuration_a = EmbeddedConfiguration()
    configuration_b = EmbeddedConfiguration()
    configuration_a.member = configuration_b
    configuration_b.member = configuration_a
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell()])
    simulation.configuration = configuration_a

    simulation.compile()
    first_compile_ID = simulation.compile_ID

    assert configuration_a.compile_ID == first_compile_ID
    assert configuration_b.compile_ID == first_compile_ID

    simulation.compile()

    assert simulation.compile_ID != first_compile_ID
    assert configuration_a.compile_ID == simulation.compile_ID
    assert configuration_b.compile_ID == simulation.compile_ID


def test_material_canonicalizes_composition_before_member_compilation(monkeypatch):
    # Replace library loading with the minimal state needed for this unit test
    def compile_nuclide(nuclide, simulation):
        nuclide.fissionable = nuclide.name == "U235"
        nuclide.element.atomic_number = 92
        MCDCObject._compile_into_simulation(nuclide.element, simulation)
        return MCDCObject._compile_into_simulation(nuclide, simulation)

    monkeypatch.setattr(Nuclide, "_compile_into_simulation", compile_nuclide)

    material_a = mcdc.Material(number_density={"U235": 1.0})
    material_b = mcdc.Material(number_density={"U235": 2.0})
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell()])
    simulation.compile()

    material_a._compile_into_simulation(simulation)
    material_b._compile_into_simulation(simulation)

    assert len(simulation.nuclides) == 1
    assert material_a.nuclides == simulation.nuclides
    assert material_b.nuclides == simulation.nuclides
    assert material_a.fissionable
    assert material_b.fissionable


def test_simulation_compilation_finalizes_model_wide_state():
    source_a = mcdc.Source(probability=1.0)
    source_b = mcdc.Source(probability=3.0)
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell()])
    simulation.set_sources([source_a, source_b])
    simulation.settings.neutron_eigenvalue_mode = True
    simulation.settings.N_inactive = 2
    simulation.settings.N_cycle = 4
    simulation.settings.k_init = 1.25

    simulation.compile()

    assert np.allclose([source_a.probability, source_b.probability], [0.25, 0.75])
    np.testing.assert_allclose(simulation.source_cdf, [0.0, 0.25, 1.0])
    assert simulation.k_eff == 1.25
    assert not simulation.cycle_active
    assert simulation.k_cycle.shape == (4,)
    assert simulation.gyration_radius.shape == (4,)


def test_simulation_compilation_sets_particle_bank_capacities():
    simulation = mcdc.Simulation()
    simulation.set_model([mcdc.Cell()])
    simulation.settings.N_particle = 100
    simulation.settings.N_census = 2
    simulation.settings.N_batch = 2
    simulation.settings.active_bank_buffer = 11
    simulation.settings.census_bank_buffer_ratio = 2.0
    simulation.settings.source_bank_buffer_ratio = 3.0
    simulation.settings.future_bank_buffer_ratio = 4.0

    simulation.compile()

    N_work = int(np.ceil(100 / simulation.mpi_size))
    assert simulation.bank_active.size[0] == 11
    assert simulation.bank_census.size[0] == 2 * N_work
    assert simulation.bank_source.size[0] == 3 * N_work
    assert simulation.bank_future.size[0] == 4 * N_work


def test_simulation_rejects_an_empty_root_universe(capsys):
    simulation = mcdc.Simulation()

    with pytest.raises(SystemExit):
        simulation.compile()

    assert "root universe is empty" in capsys.readouterr().out
