WOMBAT
=====

Overview
--------

The land-based and offshore Windfarm Operations and Maintenance cost-Beneft Anaylysis Tool (WOMBAT) is a low fidelity,
process-based, discrete event simulation model to understand the cost, energy production, and downtime implications
of technological and maintenance-based changes to the operations and maintenance (O&M) phase of the wind life cycle.

WOMBAT allows for the modeling of arbitrarily simple or complex wind turbines, substations, cables, and hydrogen
electrolyzers through fixed-interval maintenance and Weibull-distributed failure events. Paired with the ability
to generically model many servicing equipment, WOMBAT enables users to model a plethora of wind O&M scenarios.

Documentation
-------------

WOMBAT maintains its own Github `repository <https://github.com/WISDEM/WOMBAT>`_ and
`documentation <https://wisdem.github.io/WOMBAT/>`_. WISDEM uses the default scenarios included in
the WOMBAT package, so annual updates for inflation and improved assumptions are automatically
applied to the the model.


Usage
_____

WOMBAT can be easily used as a standalone module through WISDEM or by installing from its own
`repository <https://github.com/WISDEM/WOMBAT>`_ as a separate project. For examples and
documentation on WOMBAT usage, please read the
`How To Use WOMBAT guide <https://wisdem.github.io/WOMBAT/examples/how_to.html>`_ and the linked
`API reference <https://wisdem.github.io/WOMBAT/API/index.html>`_ guides. When using WOMBAT through
WISDEM, use the following import:

>>> import wisdem.wombat

instead of 

>>> import wombat

Distance to the base
--------------------

On land, ``equipment_dispatch_distance`` is the distance that the trucks travel every day. The crawler crane stays at the wind farm until its work is done, and its way there is part of the mobilization. Up to version 4.4 the crane returned to the base after every shift, at 1.6 km/h, so that distances of more than a few kilometers increased the operating costs several times. Offshore, crew transfer vessels that have a distance of their own in the library of WOMBAT (30 km in the default data) keep it.

Failures by fatigue
-------------------

If the modules RAWT and OpEx are both active, fatigue changes the operating costs. RAWT calculates the damage of the welds of tower and monopile, and with its options ``blade_fatigue`` and ``drivetrain_fatigue`` also that of blades, main shaft and bedplate. ``FatigueFailures`` turns it into the time to failure, and WOMBAT simulates these failures together with those of its own data. Set ``fatigue_failures: False`` in the block ``OpEx`` to leave them out.

**Time to failure.** The damage :math:`D` in the lifetime is that without safety factors, at the place where it is largest. The logarithm of the life has a normal distribution, as in section 9.1 of DNVGL-RP-C203:

- The median is the lifetime over :math:`D`, times the distance between the S-N curve and the mean of the tests: a factor of 2.5 for steel (two standard deviations of 0.20 in the decimal logarithm) and 2.3 for laminates.
- The scatter is that of the tests, of Miner's rule (coefficient of variation 0.3), and of the stress. ``stress_uncertainty`` is the coefficient of variation of the stress, 0.15 by default, which counts with the exponent of the S-N curve: 5 for steel, and that of the material for laminates.

WOMBAT needs a Weibull distribution. It has the same life as the log-normal one for probabilities of 2.3% and 50%. At 0.3% it gives up to twice the probability.

A weld that just meets its limit with ``gamma_fatigue: 1.265`` fails with a probability of 1.5 to 3.5% during the lifetime. The outputs are ``fatigue_failures.scale_...`` in years and ``fatigue_failures.probability_...``, with derivatives.

**What a failure takes.** The turbine stands still until the part is replaced. These are assumptions, since WOMBAT has no data for them:

===========  ====================================  ===================================
Part         Equipment and time                    Materials
===========  ====================================  ===================================
blade        replacement of a blade in WOMBAT      the same
shaft        replacement of the shaft in WOMBAT    the same
bedplate     replacement of the shaft in WOMBAT    the same
tower        replacement of a blade in WOMBAT      a new tower, from TowerSE
monopile     replacement of a blade in WOMBAT      a new pile, from FixedBottomSE
===========  ====================================  ===================================

**Limits.**

- The failure rates in the data of WOMBAT stay as they are. They include some failures by fatigue, which then count twice. For a design that meets its limits this is small.
- Failures of designs that are much too weak saturate cranes and vessels, and the operating costs have no meaning any more. There is a warning for that, with the names of the parts.
- WOMBAT simulates single failures at random. The costs of a wind farm of 600 MW over 20 years change by about 5% (standard deviation) with ``random_seed``, more than the effect of fatigue for a sound design. Compare averages over several seeds, or use ``probability_...``.
- No derivatives pass through these failures to the operating costs, for the same reason.
- Bearings and gears have no fatigue failures, because WISDEM does not know their load ratings.
- After the replacement of a part in a turbine that stood still, WOMBAT up to 0.13.5 has no further failures of this subassembly.
