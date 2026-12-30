.. _vvp_contributing:

=======================
Adding a benchmark case
=======================

Choose a suite by the question the case answers.
For :doc:`verification <verification/index>`, identify the solution or independent calculation that the result should approach.
For :doc:`validation <validation/index>`, identify the measured observable and how to reproduce its normalization, binning, and detector response.

Adding a case to an existing suite
----------------------------------

#. Start with a similar case under ``cases/`` and give the new directory a descriptive name.
   Keep the model in ``input.py`` and reuse the suite's launcher and processor.
#. Add the reference solution or a way to prepare it.
   For licensed data, provide a local import script and keep the source and imported data out of Git.
#. Add the case to ``task.yaml`` using its directory name.
   Start with a small workload, then measure the runtime before setting the node count and walltime for scheduled runs.
#. Follow :doc:`running` to launch and process the case.
   Check the units, normalization, uncertainties, and plot labels against the reference.
   Confirm that the root processor collects the figures and that the release filenames are unique.

Suite conventions
-----------------

**Verification.** Use ``cases/<case>/`` for the model and reference.
The case's ``process.py`` evaluates convergence across sampling levels.
The case's ``plot.py`` compares the highest-statistics solution with the reference.

**SINBAD validation.** Group related configurations under ``cases/<benchmark>/cases/<case>/``.
Put the MC/DC input in ``mcdc/`` and the optional OpenMC input in ``openmc_/``.
Share the reference import and comparison processor at the benchmark level.
For a new benchmark, register its runnable cases in the suite's ``util.py``.

Place ``model-notes.md`` at the narrowest level common to the affected cases.
Identify the primary and secondary references, then explain departures from those references, their rationale, and how they could affect the comparison.
For example, an assumed timing response can broaden a reconstructed energy peak.
Describe the shared modeling approach on the suite page and the assumptions that affect individual comparisons in the model notes.

Documenting a verification case
-------------------------------

Add a case page to the corresponding suite under ``verification/`` and list it in the suite's ``index.rst``.
The :doc:`verification overview <verification/index>` explains how to read convergence trends.
The suite page defines the sampling levels, reference, and error or difference metrics shared by its cases.

#. Describe the problem, the features it exercises, and the quantities being compared.
   Link to the case files in MC/DC-VVP.
#. Explain how the reference is obtained.
   For a variant of an existing problem, link to the shared derivation and describe what changes, as in :doc:`verification/analytical/multigroup/fixed_source/azurv1_sub`.
#. Present the convergence plots and the solution at the largest sample size.
   Discuss any persistent discrepancies and where they occur.

Documenting a validation benchmark
----------------------------------

In the MC/DC documentation, add ``validation/<suite>/<benchmark>.rst`` and list it in the suite's ``index.rst``.
For a new suite, create ``validation/<suite>/index.rst`` and add it to the :doc:`validation overview <validation/index>`.
Use the suite page for any plotting conventions specific to that suite.

Use :doc:`validation/sinbad/fng-tud-sic` as an example for a benchmark with several cases.

#. Introduce the experiment, the measured quantity, and the configurations being compared.
#. Explain how the simulation tally becomes the measured observable.
   Link to the case files and model notes.
#. Report the :ref:`standard validation metrics <vvp_validation_metrics>` for each code and explain any excluded points.
   Discuss discrepancies and uncertainties alongside the individual comparisons.
