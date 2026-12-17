import mcdc

from mcdc.transport.simulation import surface_crossing


def test_cell_current_tally_scores_crossing_of_neighbor_coincident_surface(
    material_mg, prepare_simulation, crossing_particle, bin_value
):
    # Each cell bounds itself with its own copy of the x = 0 plane.
    left_mid = mcdc.Surface.PlaneX(x=0.0)
    right_mid = mcdc.Surface.PlaneX(x=0.0)
    left = mcdc.Cell(region=+mcdc.Surface.PlaneX(x=-1.0) & -left_mid, fill=material_mg)
    right = mcdc.Cell(region=+right_mid & -mcdc.Surface.PlaneX(x=1.0), fill=material_mg)
    tally_obj = mcdc.Tally(cell=right, scores=["current-in"])

    mcdc_container, data = prepare_simulation(cells=[left, right], tallies=[tally_obj])
    mcdc_struct = mcdc_container[0]
    tally = mcdc_struct["surface_crossing_tallies"][tally_obj.sub_ID]

    particle_container = crossing_particle(left_mid.ID, x=0.0, ux=0.5, cell_ID=left.ID)
    surface_crossing(particle_container, mcdc_struct, data)

    assert bin_value(tally, mcdc_struct, data) == 2.0
