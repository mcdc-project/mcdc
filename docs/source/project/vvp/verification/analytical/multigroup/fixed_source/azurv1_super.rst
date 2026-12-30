.. _project_vvp_fixed_source_azurv1_super:

======================
Supercritical AZURV1
======================

`MC/DC-VVP case files <https://github.com/mcdc-project/mcdc-vvp/tree/ccc8019f89d3c6776e5306efff938e4dddbc00cf/verification/analytical/multigroup/fixed_source/cases/azurv1_super>`_

Problem setup
-------------

This variant retains the infinite one-group medium, instantaneous isotropic point source, and space-time tally of the base :doc:`azurv1` case.
Capture, scattering, and fission cross sections remain :math:`1/3`, but the prompt fission yield is increased from 2.0 to 2.3.
The combined scattering and fission production ratio is consequently 1.1, producing a growing supercritical response.

Exercised features
------------------

- One-dimensional time-dependent transport in an effectively infinite medium.
- Instantaneous isotropic point-source sampling.
- Capture, isotropic scattering, and prompt-fission branching in a supercritical medium.
- Space-time mesh-flux tallying over a growing particle population.

Reference solution
------------------

The :ref:`AZURV1 solution <vvp_azurv1_solution>` uses the modified production ratio :math:`c=1.1` for this case.

Results
-------

.. grid:: 1 2 2 2
   :gutter: 2

   .. grid-item::

      .. figure:: https://github.com/mcdc-project/mcdc/releases/download/vvp-dev/verification--analytical--multigroup--fixed_source--convergence--azurv1_super_flux.png
         :alt: Flux convergence for supercritical AZURV1.

         Relative space-time flux error for the supercritical medium.

   .. grid-item::

      .. figure:: https://github.com/mcdc-project/mcdc/releases/download/vvp-dev/verification--analytical--multigroup--fixed_source--comparison--azurv1_super_flux.gif
         :alt: Animated flux comparison for supercritical AZURV1.

         Highest-statistics MC/DC and analytical flux throughout the transient.

The error trend remains statistically consistent as the particle count increases, and the evolving profile agrees with the analytical supercritical response.

Reference
---------

- B. D. Ganapol, R. S. Baker, J. A. Dahl, and R. E. Alcouffe, `Homogeneous Infinite Media Time-Dependent Analytical Benchmarks <https://www.osti.gov/biblio/975281>`_, LA-UR-01-1854, 2001.
