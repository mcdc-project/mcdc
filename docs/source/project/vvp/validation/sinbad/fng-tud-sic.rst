.. _vvp_fng_tud_sic:

===========
FNG/TUD SiC
===========

How does the neutron spectrum change as neutrons penetrate a silicon carbide shield?
In the FNG/TUD experiment, a deuterium–tritium (D–T) source irradiates a silicon carbide block.
An NE213 scintillator measures the spectrum at four depths along the beam axis.
Each calculation places the detector and its light guide at one of these positions.

.. figure:: ../../../../images/project/vvp/fng-tud-sic.svg
   :width: 100%
   :alt: The four detector centers lie 12.70, 27.94, 43.18, and 58.42 cm inside the silicon carbide block.

The model represents the silicon carbide bricks as a homogeneous block measuring approximately :math:`45.7 \times 45.7 \times 71.1` cm.
A point source 5.3 cm upstream of the front face samples the tabulated joint distribution of neutron energy and emission angle.

The detector tally accumulates neutron track length in each experimental energy bin.
Dividing by the scintillator volume and bin width gives the differential fluence per source neutron.

See the `case files <https://github.com/mcdc-project/mcdc-vvp/tree/ccc8019f89d3c6776e5306efff938e4dddbc00cf/validation/sinbad/cases/fng-tud-sic>`_ and `model notes <https://github.com/mcdc-project/mcdc-vvp/blob/ccc8019f89d3c6776e5306efff938e4dddbc00cf/validation/sinbad/cases/fng-tud-sic/model-notes.md>`_ for the inputs and rationale.

Neutron spectra
---------------

Select a detector depth to compare the measured spectrum with MC/DC and OpenMC.

.. tab-set::

   .. tab-item:: P1 · 12.70 cm

      .. figure:: https://github.com/mcdc-project/mcdc/releases/download/vvp-dev/validation--sinbad--comparison--fng-tud-sic_p1_neutron_spectrum.png
         :width: 100%
         :alt: At P1 both calculations overpredict the measured D–T peak and much of the intermediate-energy spectrum.

   .. tab-item:: P2 · 27.94 cm

      .. figure:: https://github.com/mcdc-project/mcdc/releases/download/vvp-dev/validation--sinbad--comparison--fng-tud-sic_p2_neutron_spectrum.png
         :width: 100%
         :alt: At P2 both calculations follow the measured spectrum closely at low energies and overpredict near 7 MeV.

   .. tab-item:: P3 · 43.18 cm

      .. figure:: https://github.com/mcdc-project/mcdc/releases/download/vvp-dev/validation--sinbad--comparison--fng-tud-sic_p3_neutron_spectrum.png
         :width: 100%
         :alt: At P3 the geometric mean C/E is close to one even though the high-energy peak is displaced.

   .. tab-item:: P4 · 58.42 cm

      .. figure:: https://github.com/mcdc-project/mcdc/releases/download/vvp-dev/validation--sinbad--comparison--fng-tud-sic_p4_neutron_spectrum.png
         :width: 100%
         :alt: At P4 the spectrum is attenuated and the relative statistical uncertainties are larger.

MC/DC and OpenMC track one another closely at all four positions.
At P1, both overpredict the D–T peak, and the ratio changes sharply across its flanks.
At this shallow depth, the peak is particularly sensitive to the source energy and angle distribution.
Agreement with the measured D–T peak generally improves as the detector moves farther from the source.
At P3, the calculated peak is still shifted in energy even though the geometric mean C/E is nearly one.
At P4, fewer neutrons reach the detector, increasing the statistical uncertainty.
