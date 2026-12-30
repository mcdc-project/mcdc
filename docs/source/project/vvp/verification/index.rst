.. _project_vvp_verification:

============
Verification
============

Verification checks whether MC/DC correctly implements its mathematical models and numerical methods.
:doc:`Unit tests <../../../developer_guide/contributing/unit_testing>` verify individual components in isolation.
The MC/DC-VVP suites exercise those components together in complete transport problems, from source sampling through particle tracking and interactions to tallying.

Verification suites
-------------------

The suites differ in how they establish a reference for comparison.

**Analytical verification** compares MC/DC with a known solution.
The reference may come from an analytical derivation, a numerical evaluation of a semi-analytical solution, or a manufactured solution for which the source is chosen to produce a prescribed result.

.. toctree::
   :maxdepth: 1

   analytical/multigroup/fixed_source/index
   analytical/multigroup/k_eigenvalue/index

**Code-to-code verification** compares independent implementations of the same transport problem.
The problem must be known to have a unique solution, and every participating code must be able to approach that exact solution arbitrarily closely.
Even when the solution is unknown analytically, the differences between codes should tend to zero as statistical and numerical errors vanish.
Agreement increases confidence in the implementations, although the codes may share a bias.

.. toctree::
   :maxdepth: 1

   code_to_code/multigroup/fixed_source/index

See :ref:`vvp_sampling` for sampling settings and reference data.

.. _vvp_verification_results:

Reading verification results
-----------------------------

The convergence plots show how an error relative to a known solution or a difference between codes changes as the sample size :math:`N` increases.
Each point represents a calculation of the same physical problem at a different sampling level.
The suite pages define the sample size and the metrics used for each comparison.

When Monte Carlo sampling error dominates, quadrupling :math:`N` typically halves the error.
The :math:`N^{-1/2}` guide shows this expected slope.
Individual estimates fluctuate, so a single point close to the reference says little about convergence.
A persistent plateau can indicate a systematic discrepancy or a limit in the accuracy of the reference.

The solution plots and animations show the results at the largest sample size.
They help locate discrepancies that a single error metric can obscure, such as a difference concentrated near a material interface or during a short interval of a transient.
