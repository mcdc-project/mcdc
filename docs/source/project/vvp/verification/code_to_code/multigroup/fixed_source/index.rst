====================================
Code-to-code multigroup fixed source
====================================

Multigroup benchmarks specify the energy groups, cross sections, and group-to-group transfer probabilities directly.
With the same interaction data, geometry, source, and initial and boundary conditions, the codes solve the same transport equation.
The prescribed group structure is part of the problem definition.
Each code can therefore approach the exact solution of the multigroup problem without refining the energy groups.
As the number of histories increases, estimates for each matching tally bin should converge to the same value.

The MC/DC and OpenMC results shown here use five sampling levels and 30 batches per level.
Each case links to the Zenodo record containing its benchmark definition and archived OpenMC results.

.. _vvp_code_comparison_metrics:

Reading the comparisons
-----------------------

The horizontal axis gives the total number of particle histories across all batches.
At each sampling level, the codes use matched particle counts and both contribute statistical uncertainty to the difference.

For each tally bin, the mean of the participating codes at the largest shared sample size sets a fixed scale for all comparisons.
The reference animation shows this mean, which is itself a statistical estimate of the common solution.
The difference plots show where the codes disagree relative to that scale.
The 2-norm summarizes differences across bins, while the maximum highlights the largest relative difference in any bin.

.. dropdown:: How the pairwise differences are calculated

   .. include:: ../../../_derivations/code_to_code.inc

Transient problems
------------------

.. toctree::
   :maxdepth: 1

   c5g7-4phase
   kobayashi
