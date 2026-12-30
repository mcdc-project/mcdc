.. _vvp_oktavian_si_60:

==============
OKTAVIAN Si-60
==============

The OKTAVIAN experiment measures neutron leakage from a 60 cm diameter sphere of granular silicon surrounding a deuterium–tritium (D–T) source.
An NE-218 scintillator at 55° to the deuteron beam records neutron arrival times.
The comparison therefore depends on how the experiment infers energy from time of flight (TOF).

.. figure:: ../../../../images/project/vvp/oktavian-si-60.svg
   :width: 100%
   :alt: Neutrons travel from the silicon sphere through the pre-collimator and shielding to a detector about 11 m from the target.

See the `case files <https://github.com/mcdc-project/mcdc-vvp/tree/ccc8019f89d3c6776e5306efff938e4dddbc00cf/validation/sinbad/cases/oktavian-si-60/cases/neutron_leakage>`_ and `model notes <https://github.com/mcdc-project/mcdc-vvp/blob/ccc8019f89d3c6776e5306efff938e4dddbc00cf/validation/sinbad/cases/oktavian-si-60/cases/neutron_leakage/model-notes.md>`_ for the model and assumptions.

Reconstructing energy from time of flight
-----------------------------------------

Both codes tally neutron track length in the detector in 0.25 ns time bins from 0 to 500 ns.
The resolution function for the 55° detector is unavailable.
Following the SINBAD evaluators, the processor shifts each time-bin center by −2 ns and applies a Gaussian response with a standard deviation of 3.5 ns.

For a flight path :math:`L = 10.9745` m to the detector center, the reconstructed kinetic energy is

.. math::

   E(t) = m_n c^2 \left[\frac{1}{\sqrt{1-(L/ct)^2}} - 1\right].

The processor converts each measured energy interval to its corresponding time interval and integrates the Gaussian response over it.
These probabilities distribute the tally from each time bin among the energy bins.
The processor divides by the detector volume and energy-bin width and multiplies by :math:`4\pi L^2` to obtain leakage per MeV per source neutron.
It converts the measured leakage per unit lethargy to the same units using :math:`\ln(E_\mathrm{high}/E_\mathrm{low}) / \Delta E`.

Neutron leakage
---------------

.. figure:: https://github.com/mcdc-project/mcdc/releases/download/vvp-dev/validation--sinbad--comparison--oktavian-si-60_neutron_leakage.png
   :width: 100%
   :alt: Both codes reproduce the main D–T peak and overpredict parts of its shoulders. The highest three energy bins are shaded.

MC/DC and OpenMC give nearly identical spectra, with geometric mean C/E values of 1.121 and 1.125, respectively.
Both reproduce the height of the main D–T peak but overpredict leakage in several neighboring bins.
The assumed timing response affects the shape of the peak.
A shorter apparent flight time maps to a higher energy, so reconstructed events can exceed the 14.89 MeV source maximum.

**Comparison range.** Room scattering and background subtraction are poorly characterized below 3 MeV.
The plot includes all complete bins above that threshold, from 3.0288 to 20.25 MeV.
Each of the last three measurements (17.429–20.25 MeV) is consistent with zero within two standard deviations.
Dividing by these small measurements makes C/E unstable, so the shaded bins are excluded from both summary statistics.

**Statistical uncertainty.** Several time bins contribute to each energy bin, and neither code reports their covariances.
The processor assumes full positive correlation when combining their standard errors.
The confidence interval widths and RMS relative standard errors are therefore upper bounds for the assumed timing response.
They exclude uncertainty in the timing correction itself.
