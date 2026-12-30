==================================
Analytical multigroup fixed source
==================================

These problems specify the source and multigroup interaction data.
The calculations test steady-state and transient quantities such as angular flux, scalar flux, and neutron density against known solutions.

Reading the convergence plots
------------------------------

The horizontal axis gives the number of source particles per batch.
The batch count stays fixed as the particle count increases.
The 2-norm summarizes discrepancies across the tally bins, while the maximum highlights a single bin.
The normalization depends on the reference solution, so the most useful comparison is the trend within each case.

.. dropdown:: How the errors are calculated

   Let :math:`C_i` and :math:`R_i` denote the calculated and reference values in bin :math:`i`, and let :math:`B` be the number of bins.

   **Absorbium, manufactured two-group slab, Reed's problem, and SHEM-361.**
   The processor uses the relative error in each bin.

   .. math::

      d_i = \frac{C_i-R_i}{R_i}, \qquad
      e_2 = \frac{\sqrt{\sum_i d_i^2}}{B}, \qquad
      e_{\max} = \max_i |d_i|.

   A bin with a small reference value can dominate the maximum even when its absolute error is small.

   **Isotropic-beam slab and AZURV1.**
   These transient solutions can vanish in parts of the space-time grid.
   The processor normalizes the errors using the reference field as a whole.

   .. math::

      e_2 = \frac{\lVert C-R\rVert_2}{\sqrt{B}\,\lVert R\rVert_2},
      \qquad e_{\max} = \frac{\max_i(C_i-R_i)}{\max_i R_i}.

   Here the maximum measures the largest signed excess over the reference.

Slab problems
-------------

.. toctree::
   :maxdepth: 1

   slab_absorbium
   mms_two_group_slab
   slab_isobeam_td
   reed

AZURV1 transients
-----------------

.. toctree::
   :maxdepth: 1

   azurv1
   azurv1_sub
   azurv1_super
   azurv1-census
   azurv1-census-tally
   azurv1-basic_techniques
   azurv1-weight_windows

Infinite-medium SHEM-361 problems
---------------------------------

.. toctree::
   :maxdepth: 1

   inf_shem361
   inf_shem361-weight_windows
   inf_shem361_td
   inf_shem361_td-census
