.. _project_vvp_validation:

==========
Validation
==========

Validation compares a calculated observable with a measurement.
The result depends on the transport algorithm, nuclear data, and how closely the model represents the experiment.
When different transport codes agree with one another but differ from the measurement, examine the assumptions and data they share.

Validation suites
-----------------

Each suite groups related experimental benchmarks.
A benchmark can include several cases, such as measurements at different detector positions.

.. toctree::
   :maxdepth: 1

   sinbad/index

Interpreting results
--------------------

Start with the measured quantity and check how the calculation reproduces the experimental conditions and detector response.
Compare the size and pattern of any discrepancies with the measurement uncertainty and the statistical uncertainty of the calculation.

Each benchmark or case has a ``model-notes.md`` file in MC/DC-VVP.
It records departures from the experimental description or reference calculations and explains choices that can affect the comparison.

Comparison plots
----------------

Each figure shows the calculated and measured values alongside the calculation-to-experiment ratios (C/E).
The two views share an axis so that each ratio lines up with the values used to calculate it.

Typically, two panels share a horizontal axis.
The upper panel compares each code's predictions with the measurements, and the lower panel shows the corresponding C/E ratios.
A ratio of one indicates agreement, while a ratio of 1.2 means the calculation exceeds the measurement by 20%.

The legend identifies the measurements and each code's results by line style, color, or marker.
Each code retains the same style in both panels.

- **Measurements.** The uncertainty band spans one standard deviation on either side of the measured value.
  In the C/E panel, it shows the relative experimental uncertainty centered on one.
- **Calculations.** Each code's shaded band shows a 95% confidence interval based on the batch standard error and Student's :math:`t` distribution.

.. _vvp_validation_metrics:

Standard validation metrics
---------------------------

All validation suites report the geometric mean C/E and RMS relative SE for each code.
For comparison point :math:`i`, let :math:`C_i` be the calculated value, :math:`E_i` the experimental value, and :math:`s_i` the Monte Carlo standard error of :math:`C_i`.
Both metrics use the same :math:`n` points with positive, finite C/E ratios.
Each point carries equal weight.
Benchmark pages explain any additional exclusions, such as measurements consistent with zero.

**Geometric mean C/E** summarizes the typical ratio of calculation to experiment.

.. math::

   \text{Geometric mean C/E}
      = \exp\left(\frac{1}{n}\sum_i \ln\frac{C_i}{E_i}\right).

Values above one indicate overall overprediction, and values below one indicate overall underprediction.
Inspect the individual ratios as well.
For example, ratios of 2 and 0.5 have a geometric mean of one even though both predictions differ from the measurements by a factor of two.

**Root mean square relative standard error (RMS relative SE)** summarizes the statistical precision of the calculation.

.. math::

   \text{RMS relative SE}
      = \sqrt{\frac{1}{n}\sum_i\left(\frac{s_i}{C_i}\right)^2}.

A smaller percentage indicates greater Monte Carlo precision.
This metric excludes experimental, nuclear data, and modeling uncertainties.
It does not give the uncertainty of the geometric mean C/E.
