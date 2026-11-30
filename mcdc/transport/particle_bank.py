# pyright: basic

import numpy as np
import numba_mpi

from mpi4py import MPI
from numba import (
    njit,
    objmode,
)

####

import mcdc.mcdc_get as mcdc_get
import mcdc.numba_types as type_
import mcdc.transport.mpi as mpi
import mcdc.transport.particle as particle_module
import mcdc.transport.technique as technique
import mcdc.transport.util as util

from mcdc.constant import *
from mcdc.print_ import print_error

# =============================================================================
# Bank size
# =============================================================================


@njit
def get_bank_size(bank):
    return bank["size"][0]


@njit
def set_bank_size(bank, value):
    bank["size"][0] = value


@njit
def add_bank_size(bank, value):
    # Perform atomic increment to the bank size; return the initial size
    return util.atomic_add(bank["size"], 0, value)


# =============================================================================
# Bank and pop particle
# =============================================================================


@njit
def _bank_particle(particle_container, bank):
    # Check if bank is full
    if get_bank_size(bank) == bank["particle_data"].shape[0]:
        report_full_bank(bank)

    # Set particle data
    idx = add_bank_size(bank, 1)

    particle_module.copy(bank["particle_data"][idx : idx + 1], particle_container)


@njit
def bank_active_particle(particle_container, program):
    simulation = util.access_simulation(program)
    bank = simulation["bank_active"]
    _bank_particle(particle_container, bank)


@njit
def bank_census_particle(particle_container, program):
    simulation = util.access_simulation(program)
    bank = simulation["bank_census"]
    _bank_particle(particle_container, bank)


@njit
def bank_future_particle(particle_container, program):
    simulation = util.access_simulation(program)
    bank = simulation["bank_future"]
    _bank_particle(particle_container, bank)


@njit
def bank_source_particle(particle_container, simulation):
    bank = simulation["bank_source"]
    _bank_particle(particle_container, bank)


@njit
def pop_particle(particle_container, bank):
    # Check if bank is empty
    if get_bank_size(bank) == 0:
        report_empty_bank(bank)

    # Decrement bank size
    idx = add_bank_size(bank, -1) - 1
    particle_module.copy(particle_container, bank["particle_data"][idx : idx + 1])

    # Set default IDs and event for the live particle
    particle = particle_container[0]
    particle["alive"] = True
    particle["material_ID"] = -1
    particle["cell_ID"] = -1
    particle["surface_ID"] = -1
    particle["event"] = EVENT_NONE


@njit
def report_full_bank(bank):
    with objmode():
        print_error("Particle %s bank is full." % bank["tag"])


@njit
def report_empty_bank(bank):
    with objmode():
        print_error("Attempting to get a particle from an empty %s bank." % bank["tag"])


# ======================================================================================
# Future bank management
# ======================================================================================


@njit
def promote_future_particles(program, data):
    simulation = util.access_simulation(program)

    # Get the banks
    future_bank = simulation["bank_future"]

    # Get the next census time
    idx = simulation["idx_census"] + 1
    next_census_time = mcdc_get.settings.census_time(idx, simulation["settings"], data)

    # Particle container
    particle_container = util.local_array(1, type_.particle_data)
    particle = particle_container[0]

    # Loop over all particles in future bank
    initial_size = get_bank_size(future_bank)
    for i in range(initial_size):
        # Get the next future particle index
        #   NOTE: future bank size decreases as particles are promoted to census bank
        idx = i - (initial_size - get_bank_size(future_bank))
        particle_module.copy(
            particle_container, future_bank["particle_data"][idx : idx + 1]
        )

        # Promote the future particle to census bank
        if particle["t"] < next_census_time:

            bank_census_particle(particle_container, program)
            j = add_bank_size(future_bank, -1) - 1

            # Consolidate the emptied space in the future bank
            particle_module.copy(
                future_bank["particle_data"][idx : idx + 1],
                future_bank["particle_data"][j : j + 1],
            )


# ======================================================================================
# All-bank management
# ======================================================================================


@njit
def manage_particle_banks(simulation):
    master = simulation["mpi_master"]
    serial = simulation["mpi_size"] == 1

    # TIMER: bank management
    time_start = 0.0
    if master:
        time_start = numba_mpi.wtime()
    time_spent = -time_start

    # Reset source bank
    set_bank_size(simulation["bank_source"], 0)

    # Normalize weight
    if simulation["settings"]["neutron_eigenvalue_mode"]:
        normalize_weight(
            simulation["bank_census"], simulation["settings"]["N_particle"]
        )

    # Population control
    if simulation["technique"]["population_control"]["active"]:
        technique.population_control(simulation)
    else:
        # Swap census and source bank
        source_bank = simulation["bank_source"]
        census_bank = simulation["bank_census"]

        size = get_bank_size(census_bank)
        if size >= source_bank["particle_data"].shape[0]:
            report_full_bank(source_bank)

        # TODO: better alternative?
        source_bank["particle_data"][:size] = census_bank["particle_data"][:size]
        set_bank_size(source_bank, size)

    # Redistribute work and rebalance bank size across MPI ranks
    if serial:
        mpi.distribute_work(get_bank_size(simulation["bank_source"]), simulation)
    else:
        bank_rebalance(simulation)

    # Reset census bank
    set_bank_size(simulation["bank_census"], 0)

    # TIMER: bank management
    time_end = 0.0
    if master:
        time_end = numba_mpi.wtime()
    time_spent += time_end
    if master:
        simulation["runtime_bank_management"] += time_spent


# ======================================================================================
# Bank size parallel rebalance
# ======================================================================================


@njit
def bank_rebalance(simulation):
    # Scan the bank
    idx_start, N_local, N = bank_scanning(simulation["bank_source"], simulation)
    idx_end = idx_start + N_local
    mpi.distribute_work(N, simulation)

    # Abort if source bank is empty
    if N == 0:
        return

    # Rebalance not needed if there is only one rank
    if simulation["mpi_size"] <= 1:
        return

    # Some constants
    #   [idx_start, idx_end)   : global indices of the particles this rank holds
    #   [work_start, work_end) : global indices this rank should hold
    work_start = simulation["mpi_work_start"]
    work_end = work_start + simulation["mpi_work_size"]
    left = simulation["mpi_rank"] - 1
    right = simulation["mpi_rank"] + 1

    #   Number of particles to send to and receive from each neighbor.
    #   Both neighbors of a boundary compute the same number, so no message is
    #   needed to tell the receiver how many particles are coming.
    n_send_left = max(0, work_start - idx_start)
    n_recv_left = max(0, idx_start - work_start)
    n_send_right = max(0, idx_end - work_end)
    n_recv_right = max(0, work_end - idx_end)

    # Flags if need to receive first
    receive_first = False
    if n_recv_left > 0:
        receive_first = idx_start >= work_end
    if n_recv_right > 0:
        receive_first = idx_end <= work_start

    # Work directly in the source bank (local to this rank, positions 0..size-1)
    bank = simulation["bank_source"]
    particles = bank["particle_data"]
    capacity = particles.shape[0]
    size = get_bank_size(bank)

    temp = np.empty(
            simulation["mpi_work_size"], dtype=type_.particle_data
        )


    # Pass-through ranks receive first
    # Nothing has been sent yet, so moving particles in the bank is safe here.

    if receive_first:
        if n_recv_left > 0:
            if size + n_recv_left > capacity:
                report_full_bank(bank)
            # Shift particles up to make room at the front
            #   (moving up: copy back to front so nothing is overwritten early)
            for i in range(size - 1, -1, -1):
                particles[i + n_recv_left] = particles[i]
            numba_mpi.recv(particles[:n_recv_left].view(np.uint8), left, 0)
            size += n_recv_left
            n_recv_left = 0
        if n_recv_right > 0:
            if size + n_recv_right > capacity:
                report_full_bank(bank)
            # Append at the end
            numba_mpi.recv(
                particles[size : size + n_recv_right].view(np.uint8), right, 0
            )
            size += n_recv_right
            n_recv_right = 0

    # receive into temp array
    n_keep = size - n_send_left - n_send_right
    status_recv_left, req_recv_left = numba_mpi.irecv(temp[:n_recv_left].view(np.uint8), left, 0)
    status_recv_right, req_recv_right = numba_mpi.irecv(temp[n_recv_left + n_keep:].view(np.uint8), right, 0)

    # send particles
    status_send_left, req_send_left = numba_mpi.isend(particles[:n_send_left].view(np.uint8), left, 0)
    status_send_right, req_send_right = numba_mpi.isend(particles[n_send_left + n_keep:].view(np.uint8), right, 0)

    # kept particles
    temp[n_recv_left:n_recv_left + n_keep] = particles[n_recv_left:n_recv_left + n_keep]

    numba_mpi.waitall([req_recv_left, req_recv_right, req_send_left, req_send_right])

    particles = temp

    set_bank_size(bank, n_recv_left + n_keep + n_recv_right)


@njit
def bank_rebalance_v1(simulation):
    # Scan the bank
    idx_start, N_local, N = bank_scanning(simulation["bank_source"], simulation)
    idx_end = idx_start + N_local
    mpi.distribute_work(N, simulation)

    # Abort if source bank is empty
    if N == 0:
        return

    # Rebalance not needed if there is only one rank
    if simulation["mpi_size"] <= 1:
        return

    # Some constants
    #   [idx_start, idx_end)   : global indices of the particles this rank holds
    #   [work_start, work_end) : global indices this rank should hold
    work_start = simulation["mpi_work_start"]
    work_end = work_start + simulation["mpi_work_size"]
    left = simulation["mpi_rank"] - 1
    right = simulation["mpi_rank"] + 1

    #   Number of particles to send to and receive from each neighbor.
    #   Both neighbors of a boundary compute the same number, so no message is
    #   needed to tell the receiver how many particles are coming.
    n_send_left = max(0, work_start - idx_start)
    n_recv_left = max(0, idx_start - work_start)
    n_send_right = max(0, idx_end - work_end)
    n_recv_right = max(0, work_end - idx_end)

    # Flags if need to receive first
    receive_first = False
    if n_recv_left > 0:
        receive_first = idx_start >= work_end
    if n_recv_right > 0:
        receive_first = idx_end <= work_start

    # Work directly in the source bank (local to this rank, positions 0..size-1)
    bank = simulation["bank_source"]
    particles = bank["particle_data"]
    capacity = particles.shape[0]
    size = get_bank_size(bank)


    # Pass-through ranks receive first
    # Nothing has been sent yet, so moving particles in the bank is safe here.

    if receive_first:
        if n_recv_left > 0:
            if size + n_recv_left > capacity:
                report_full_bank(bank)
            # Shift own particles up to make room at the front
            #   (moving up: copy back to front so nothing is overwritten early)
            for i in range(size - 1, -1, -1):
                particles[i + n_recv_left] = particles[i]
            numba_mpi.recv(particles[:n_recv_left].view(np.uint8), left, 0)
            size += n_recv_left
            n_recv_left = 0
        if n_recv_right > 0:
            if size + n_recv_right > capacity:
                report_full_bank(bank)
            # Append at the end
            numba_mpi.recv(
                particles[size : size + n_recv_right].view(np.uint8), right, 0
            )
            size += n_recv_right
            n_recv_right = 0

    # Start the sends
    # Outgoing particles are the first n_send_left and the last n_send_right.
    if n_send_left > 0:
        status, request_left = numba_mpi.isend(
            particles[:n_send_left].view(np.uint8), left, 0
        )
    if n_send_right > 0:
        status, request_right = numba_mpi.isend(
            particles[size - n_send_right : size].view(np.uint8), right, 0
        )

    # Wait until the sends finish
    if n_send_left > 0:
        numba_mpi.wait(request_left)
    if n_send_right > 0:
        numba_mpi.wait(request_right)

    # Move the kept particles into place
    # Kept particles start at n_send_left now and must start at n_recv_left.
    # At least one will be 0

    n_keep = size - n_send_left - n_send_right
    if n_recv_left + n_keep + n_recv_right > capacity:
        report_full_bank(bank)

    if n_send_left > 0: # sending, must move down
        for i in range(n_keep):
            particles[n_recv_left + i] = particles[n_send_left + i]
    elif n_recv_left > 0: # receiving, must move up
        for i in range(n_keep - 1, -1, -1):
            particles[n_recv_left + i] = particles[n_send_left + i]

    # Receive the rest
    if n_recv_left > 0:
        numba_mpi.recv(particles[:n_recv_left].view(np.uint8), left, 0)
    if n_recv_right > 0:
        start = n_recv_left + n_keep
        numba_mpi.recv(
            particles[start : start + n_recv_right].view(np.uint8), right, 0
        )

    # Set the new bank size (equals this rank's work size)
    set_bank_size(bank, n_recv_left + n_keep + n_recv_right)

# @njit
# def bank_rebalance(simulation):
#     # Scan the bank
#     idx_start, N_local, N = bank_scanning(simulation["bank_source"], simulation)
#     idx_end = idx_start + N_local
#     mpi.distribute_work(N, simulation)

#     # Abort if source bank is empty
#     if N == 0:
#         return

#     # Rebalance not needed if there is only one rank
#     if simulation["mpi_size"] <= 1:
#         return

#     # Some constants
#     work_start = simulation["mpi_work_start"]
#     work_end = work_start + simulation["mpi_work_size"]
#     left = simulation["mpi_rank"] - 1
#     right = simulation["mpi_rank"] + 1

#     # Flags if need to receive from or sent to the neighbors
#     send_to_left = idx_start < work_start
#     receive_from_left = idx_start > work_start
#     send_to_right = idx_end > work_end
#     receive_from_right = idx_end < work_end

#     # Flags if need to receive first
#     receive_first = False
#     if receive_from_left:
#         receive_first = idx_start >= work_end
#     if receive_from_right:
#         receive_first = idx_end <= work_start

#     # MPI nearest-neighbor send/receive
#     buff = np.zeros(
#         simulation["bank_source"]["particle_data"].shape[0], dtype=type_.particle_data
#     )

#     with objmode(size="int64"):
#         # Create MPI-supported numpy object
#         size = get_bank_size(simulation["bank_source"])
#         bank = np.array(simulation["bank_source"]["particle_data"][:size])

#         if receive_first:
#             if receive_from_left:
#                 bank = np.insert(bank, 0, MPI.COMM_WORLD.recv(source=left))
#                 receive_from_left = False
#             if receive_from_right:
#                 bank = np.append(bank, MPI.COMM_WORLD.recv(source=right))
#                 receive_from_right = False

#         if send_to_left:
#             n = work_start - idx_start
#             send_to_left_status = MPI.COMM_WORLD.isend(bank[:n], dest=left)
#             bank = bank[n:]
#         if send_to_right:
#             n = idx_end - work_end
#             send_to_right_status = MPI.COMM_WORLD.isend(bank[-n:], dest=right)
#             bank = bank[:-n]

#         if receive_from_left:
#             bank = np.insert(bank, 0, MPI.COMM_WORLD.recv(source=left))
#         if receive_from_right:
#             bank = np.append(bank, MPI.COMM_WORLD.recv(source=right))

#         # Wait until sent massage is received
#         if send_to_left:
#             send_to_left_status.Wait()
#         if send_to_right:
#             send_to_right_status.Wait()

#         # Set output buffer
#         size = bank.shape[0]
#         for i in range(size):
#             buff[i] = bank[i]

#     # Set source bank from buffer
#     set_bank_size(simulation["bank_source"], size)
#     for i in range(size):
#         simulation["bank_source"]["particle_data"][i] = buff[i]


# ======================================================================================
# MPI collective operations
# ======================================================================================


@njit
def bank_scanning(bank, simulation):
    N_local = get_bank_size(bank)

    rank = simulation["mpi_rank"]
    size = simulation["mpi_size"]
    counts = np.zeros(size, np.int64)
    numba_mpi.allgather(np.array([N_local]), counts, 1)
    # Starting index and global count
    idx_start = counts[:rank].sum()
    N_global = counts.sum()

    return idx_start, N_local, N_global


@njit
def bank_scanning_weight(bank, simulation):
    # Local weight CDF
    N_local = get_bank_size(bank)
    w_cdf = np.zeros(N_local + 1)
    for i in range(N_local):
        w_cdf[i + 1] = w_cdf[i] + bank["particle_data"][i]["w"]
    W_local = w_cdf[-1]

    # Gather all local weights
    rank = simulation["mpi_rank"]
    size = simulation["mpi_size"]
    weights = np.zeros(size, np.float64)
    numba_mpi.allgather(np.array([W_local]), weights, 1)

    # Starting weight
    w_start = weights[:rank].sum()
    w_cdf += w_start

    # Global weight
    W_global = weights[: size - 1].sum() + weights[size - 1]

    return w_start, w_cdf, W_global


@njit
def normalize_weight(bank, norm):
    # Get total weight
    W = total_weight(bank)

    # Normalize weight
    for i in range(get_bank_size(bank)):
        bank["particle_data"][i]["w"] *= norm / W


@njit
def total_weight(bank):
    # Local total weight
    W_local = np.zeros(1)
    for i in range(get_bank_size(bank)):
        W_local[0] += bank["particle_data"][i]["w"]

    # MPI Allreduce
    buff = np.zeros(1, np.float64)
    numba_mpi.allreduce(W_local, buff, numba_mpi.Operator.SUM)
    return buff[0]


@njit
def total_size(bank):
    # Local total weight
    local_size = np.ones(1, np.int64) * bank["size"]

    # MPI Allreduce
    buff = np.zeros(1, np.int64)
    numba_mpi.allreduce(local_size, buff, numba_mpi.Operator.SUM)

    return buff[0]
