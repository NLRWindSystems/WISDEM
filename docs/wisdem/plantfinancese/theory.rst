.. _plantfinance_theory:

Theory
------

The theory for the models in this software are based directly on the work described in the reference for the NREL Cost and Scaling Model :cite:`Fingersh2006`
and in the more recent work from Mowers and Mai, 2021 :cite`MOWERS2021106931`.
The NREL Cost and Scaling Model provides a simple cost and sizing tool to estimate wind plant cost of energy based on a small number of input parameters such as rotor diameter, hub height and rated power.
The models here extract the financial calculators from the model as stand-alone modules.

The energy production of the plant is the production of one turbine times the number of turbines, reduced by the wake losses and by the availability. The availability is the energy that the plant produces over the energy without failures and maintenance. It comes from WOMBAT if the model of operation and maintenance is active (``energy_availability``), and is 1 otherwise. Versions up to 4.4 did not count it, so that the LCOE with WOMBAT is now higher by about 2 to 6%. The losses in ``wake_loss_factor`` should then not include the availability as well.


.. bibliography:: ../../references.bib
   :filter: docname in docnames
