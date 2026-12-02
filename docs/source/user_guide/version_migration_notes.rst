Version Migration Notes
=======================

Each section describes how to update input files, data libraries, and run scripts for the indicated MC/DC release.

0.16.0 (from 0.15.3)
--------------------

- **Data.** Regenerate older native HDF5 libraries with the :doc:`0.16.0 converters <data_preparation/index>` and point ``MCDC_LIB`` at the output.
- **Materials.** Replace ``nuclide_composition`` or ``element_composition`` with ``number_density``, keeping the same atom densities.
  If you supplied composition and temperature positionally, pass ``number_density=`` and ``temperature=`` by keyword.
- **Particle transport.** Remove ``settings.set_transported_particles(...)``.
  Source species activate automatically.
  Enable additional species explicitly, for example with ``settings.electron_transport.active = True`` for electrons from a photon source.
  In HDF5 output, read the corresponding nested flag, such as ``settings/electron_transport/active``.
- **Batches.** Set ``settings.N_batch >= 2`` for fixed-source GPU runs or fixed-source runs with multiple time censuses.
- **Cones.** For ``Surface.ConeX``, ``ConeY``, and ``ConeZ``, convert ``t_sq`` to ``half_angle=np.degrees(np.arctan(np.sqrt(t_sq)))``, including positional arguments.
  For example, ``t_sq=1.0`` becomes ``half_angle=45.0``.
- **Weight windows.** Change ``weight_windows(windows, mesh, energy)`` to ``weight_windows(windows, mesh=mesh, energy=energy)``.
  The second positional argument now selects the particle species.
- **Timing runs.** Replace ``--runtime_output`` with ``--no-tally_output``.
