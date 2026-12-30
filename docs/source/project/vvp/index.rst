.. _project_vvp:

=========================================
Verification, Validation, and Performance
=========================================

`MC/DC-VVP <https://github.com/mcdc-project/mcdc-vvp>`_ brings together benchmark suites and a common workflow for assessing MC/DC.
The studies examine whether MC/DC solves the intended equations correctly, how closely its predictions match experimental measurements, and how efficiently it uses computing resources.
Repeating the same benchmarks as MC/DC evolves helps identify changes in both the calculated results and the cost of obtaining them.

.. grid:: 1 1 3 3
   :gutter: 2

   .. grid-item-card:: Verification
      :link: verification/index
      :link-type: doc
      :class-card: sd-card-hover

      Does MC/DC solve the specified equations correctly?
      Compare with analytical solutions and other codes as sampling increases.

   .. grid-item-card:: Validation
      :link: validation/index
      :link-type: doc
      :class-card: sd-card-hover

      How well does MC/DC reproduce measurements?
      Compare calculated and measured values for each quantity of interest and examine assumptions that may explain discrepancies.

   .. grid-item-card:: Performance
      :link: performance/index
      :link-type: doc
      :class-card: sd-card-hover

      How efficiently does MC/DC use computing resources as the workload and number of nodes change?

How a study works
-----------------

A **suite** groups problems that share a launch and processing workflow.
A **case** defines a particular problem, and a **task** runs that case at one sampling level.
For example, a verification case can have several tasks with increasing particle counts, while each detector position in a validation experiment can be a separate case.

`Maestro <https://github.com/LLNL/maestrowf>`_ runs the selected cases locally or on a cluster.
The suite processors turn simulation outputs into convergence plots, comparisons, and animations.
See :doc:`running` for a worked example or :doc:`contributing` to extend a suite.

Each MC/DC release includes the figures and animations for that version of the documentation.
The development documentation uses the latest results from the `rolling VVP release <https://github.com/mcdc-project/mcdc/releases/tag/vvp-dev>`_.

.. toctree::
   :hidden:

   verification/index
   validation/index
   performance/index
   running
   contributing
