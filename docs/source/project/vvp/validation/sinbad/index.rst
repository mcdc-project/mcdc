.. _vvp_validation_sinbad:

===========================
SINBAD shielding benchmarks
===========================

The SINBAD suite compares particle transport calculations with measurements from radiation shielding experiments.

How we model the experiments
----------------------------

We use the SINBAD experiment description as the primary reference for each benchmark.
The accompanying MCNP model serves as a secondary reference for details such as precise dimensions and material compositions.
Each benchmark page describes the experiment and how we obtain the measured quantity from the simulation tallies.
The linked ``model-notes.md`` records modeling assumptions, differences from the references, and the reasons for our choices when the references disagree.

Using licensed data
-------------------

The public MC/DC-VVP repository provides the models and preparation scripts without redistributing the licensed SINBAD package.
Each benchmark's ``import_reference.py`` script reads the required data from a licensed local copy of SINBAD specified with ``--reference``.
The imported data stay local and are excluded from version control and release assets.

See :ref:`vvp_sinbad` to prepare the reference data, run the models, and generate comparison plots.

Benchmarks
----------

.. toctree::
   :maxdepth: 1

   FNG/TUD SiC — Neutron spectra at four depths in silicon carbide <fng-tud-sic>
   OKTAVIAN Si-60 — Neutron leakage from a silicon sphere <oktavian-si-60>
