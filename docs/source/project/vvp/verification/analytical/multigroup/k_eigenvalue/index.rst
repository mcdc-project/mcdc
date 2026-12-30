==================================
Analytical multigroup k-eigenvalue
==================================

These problems test both the effective multiplication factor :math:`k` and the shape of the fundamental mode.
Two calculations can predict the same multiplication factor while distributing the flux differently in space or energy.

Reading the convergence plots
------------------------------

The horizontal axis gives the number of active cycles.
The number of particles per cycle and the number of inactive cycles stay fixed within each case.
Inactive cycles allow the fission source to approach its equilibrium distribution before tallying begins.

The error plots compare the estimated multiplication factor and normalized flux with the reference eigenpair.

.. math::

   e_k = \frac{|k-k_{\mathrm{ref}}|}{k_{\mathrm{ref}}},
   \qquad
   e_\phi = \frac{\lVert\phi-\phi_{\mathrm{ref}}\rVert_2}
                  {\lVert\phi_{\mathrm{ref}}\rVert_2}.

The eigenvector has arbitrary amplitude, so both fluxes are normalized to unit integral over the slab or unit sum over energy groups.
The error bars show the statistical uncertainty reported by MC/DC for each estimate of :math:`k`.
The cycle history shows how the estimate evolves through inactive and active cycles in the longest run.

Slab problems
-------------

.. toctree::
   :maxdepth: 1

   one_group_slab
   kornreich

Infinite-medium SHEM-361 problems
---------------------------------

.. toctree::
   :maxdepth: 1

   inf_shem361_subcritical
   inf_shem361_supercritical
