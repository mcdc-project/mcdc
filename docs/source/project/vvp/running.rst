.. _vvp_running:

=====================
Running a VVP study
=====================

Verification and validation studies use the same launch and processing commands.
The examples below run a verification case from the repository root and a validation case from its suite directory.

Local setup
-----------

Activate your :ref:`MC/DC environment <installation>` and open the `MC/DC-VVP checkout <https://github.com/mcdc-project/mcdc-vvp/tree/ccc8019f89d3c6776e5306efff938e4dddbc00cf>`_.
From the repository root, install the workflow and plotting dependencies and copy the configuration templates.
The ``-n`` option preserves any existing settings.

.. code-block:: bash

   python -m pip install maestrowf pyyaml numpy scipy h5py matplotlib pillow
   cp -n configs/templates/*.py configs/

Without a platform, each simulation runs locally in one CPU process.

Verification example
--------------------

Set ``configs/launch_config.py`` to select the analytical multigroup fixed-source suite.

.. code-block:: python

   SUITES = ["verification/analytical/multigroup/fixed_source"]

To run only the :doc:`Absorbium slab <verification/analytical/multigroup/fixed_source/slab_absorbium>`, keep the following entry in ``verification/analytical/multigroup/fixed_source/task.yaml``.
Save the original file if you want to restore the full suite later.

.. code-block:: yaml

   slab_absorbium:
     logN_min: 3
     logN_max: 4
     N_task: 3

Run ``python launch.py`` from the repository root and confirm the study when `Maestro <https://github.com/LLNL/maestrowf>`_ prompts you.
The case runs with 1,000, 3,162, and 10,000 particles per batch.

Maestro creates a ``maestro_run_<timestamp>/`` directory in the suite with the study logs, ``launch_config.yaml``, and ``task.yaml``.
The launcher can return before the simulations finish.
Check the status with ``maestro status <run-directory>``, using the path printed by Maestro.
Keep the inputs and task settings unchanged until the study finishes and you have processed the outputs.

Run ``python process.py`` from the repository root once the case finishes.
Look in ``results/verification/analytical/multigroup/fixed_source/`` for the convergence plots, the comparison at 10,000 particles per batch, and a copy of the task settings.

.. _vvp_sampling:

Verification settings
^^^^^^^^^^^^^^^^^^^^^

Each entry in the suite's ``task.yaml`` names a directory under ``cases/``.
A single Maestro step runs the sampling levels for that case in sequence.

- **Analytical fixed source.** Use ``logN_min`` and ``logN_max`` for the base-10 logarithms of the minimum and maximum particles per batch.
  ``N_task`` sets the number of logarithmically spaced counts, including the endpoints.
  The case input sets the batch count.
- **Analytical k-eigenvalue.** Use ``N_active_min`` and ``N_active_max`` for the active-cycle counts themselves.
  The runner generates ``N_task`` logarithmically spaced counts between them.
  The case input sets the inactive cycles and particles per cycle.
- **Code-to-code fixed source.** Keep the particle and batch counts matched to the OpenMC reference runs.
  From ``verification/code_to_code/multigroup/fixed_source/``, run ``python cases/<case>/reference.py`` for each selected case to download and verify its reference files.

.. _vvp_sinbad:

Validation example
------------------

Set ``MCDC_LIB`` to the directory containing the :ref:`continuous-energy data library <install-data-library>`.
From the repository root, enter the :doc:`SINBAD suite <validation/sinbad/index>` directory and import the licensed reference data for :doc:`FNG/TUD SiC <validation/sinbad/fng-tud-sic>` once per checkout.

.. code-block:: bash

   cd validation/sinbad
   python cases/fng-tud-sic/import_reference.py --reference /path/to/sinbad

The imported data stay local and are shared by all cases in the benchmark.
To run only detector position P1, keep the following entry in the suite's ``task.yaml``.

.. code-block:: yaml

   fng-tud-sic:
     p1:
       N_particle: 10000

Run ``python launch.py`` in the suite directory.
This runs P1 with 10,000 source particles per batch.
Launching directly from a suite bypasses the repository's ``SUITES`` selection.

MC/DC-VVP also provides a matching OpenMC model for P1.
To include it in the comparison, run the following command from the SINBAD suite directory.

.. code-block:: bash

   (cd cases/fng-tud-sic/cases/p1/openmc_ && python input.py && openmc)

After the runs finish, run ``python process.py`` in the suite directory.
The processor includes available OpenMC statepoints even if the corresponding MC/DC output is absent.
The plot in ``results/comparison/`` compares the calculated neutron spectrum with the P1 measurement.

Scheduled runs
--------------

Check ``PLATFORMS`` in ``configs/platform_config.py`` for the scheduler, launch commands, resources per node, and job limits.
Use the same platform name in ``configs/user_config.py`` and on the command line.
For example, a Dane user with access to the ``pbatch`` queue could use the following configuration.

.. code-block:: python

   USER_CONFIG = {"dane": {"account": "your_account", "queue": "pbatch"}}

Add the node count and walltime in hours to each selected case in ``task.yaml``.
For verification, budget time for **all sampling levels** in the case.

.. code-block:: yaml

   slab_absorbium:
     logN_min: 3
     logN_max: 4
     N_task: 3
     N_node: 1
     walltime: 0.5

If you already ran the Absorbium slab locally, move its output files aside before repeating it on the cluster.
Run ``python launch.py --platform dane`` from the repository root for the configured suites or from a suite directory for just that suite.
Scheduled jobs reserve whole nodes for exclusive use.
The platform configuration determines how each node is used.

- CPU platforms use one MPI rank per core.
  `Dane <https://hpc.llnl.gov/hardware/compute-platforms/dane>`_ uses 112 ranks per node.
- GPU-dominated platforms use one MPI rank per GPU.
  `Tuolumne <https://hpc.llnl.gov/hardware/compute-platforms/tuolumne>`_ runs in GPU mode with four ranks per node.

Processing and rerunning
------------------------

Verification and validation launchers reuse existing outputs for matching sampling levels.
Move previous outputs aside before changing the model, data, or platform.
A matching filename alone cannot establish that an earlier run used the same inputs.

- In a suite directory, ``python process.py`` writes to the suite's ``results/``.
  Verification requires all sampling levels for a case.
- At the repository root, ``python process.py`` checks **all registered suites**, including those outside ``SUITES``.
  It processes available outputs and moves the results into ``results/<suite>/``, replacing each collected suite's previous directory.
  Other collected suites remain in place.
- Review the collected results before running ``python prepare_release.py``.
  It rebuilds ``release/`` from PNG figures and GIF animations, joining the path components below ``results/`` with ``--``.
  For example, ``validation/sinbad/comparison/oktavian-si-60_neutron_leakage.png`` becomes
  ``validation--sinbad--comparison--oktavian-si-60_neutron_leakage.png``.

.. warning::

   Running ``python cleanup.py`` at the repository root removes generated outputs and Maestro workspaces across all registered suites and deletes the collected ``results/`` directory.
   Save any results you need first.
