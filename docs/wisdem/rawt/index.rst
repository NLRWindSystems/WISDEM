.. _rawt:

RAWT
====

RAWT (Response Amplitude for Wind Turbines) gives the loads of a whole turbine in turbulent wind and waves in the frequency domain: fatigue, largest loads, and accelerations. TowerSE and FixedBottomSE check the tower and monopile with static loads in gusts. RAWT adds the checks that need the dynamic response, in a few seconds and with derivatives for optimizations.

The module is a copy of the repository `RAWT <https://github.com/gbarter/RAWT>`_, where its theory and comparisons with OpenFAST are documented. Changes of the method belong there. Only ``wisdem/rawt/integration.py`` belongs to WISDEM.

Use
---

Set ``flag: True`` in the block ``RAWT`` of the modeling options. It needs RotorSE, DriveSE and TowerSE, and a turbine file with the gains of the controller. It works for upwind turbines on land and on monopiles. Jackets, floating turbines and downwind rotors are not connected yet.

These constraints in the analysis options use the results:

===========  ============================  ==================================================================================
Part         Constraint                    Limit
===========  ============================  ==================================================================================
tower        ``fatigue``                   life of the circumferential welds in all load cases together
tower        ``dynamic_stress``            von Mises stress for the largest loads in 10 minutes
tower        ``dynamic_global_buckling``   global buckling for these loads
tower        ``dynamic_shell_buckling``    shell buckling for these loads
tower        ``nacelle_acceleration``      largest acceleration of the top of the tower
monopile     the first four                the same for the pile
drivetrain   ``rotor_overspeed``           largest speed of the rotor relative to rated speed
===========  ============================  ==================================================================================

The folder ``examples/20_tower_fatigue`` has an optimization of a tower with them. The results are in ``rawt.constr_fatigue``, ``rawt.damage``, ``rawt.constr_stress``, ``rawt.constr_global_buckling``, ``rawt.constr_shell_buckling``, ``rawt.acceleration`` and ``rawt.overspeed``, with a column for each load case or direction.

Fatigue
-------

Each wind speed counts with its share of the time, from the Weibull distribution at the site. The damage equivalent moments of all load cases are added with Miner's rule. The S-N curve has one slope :math:`m`, and goes through the detail category :math:`\Delta\sigma_C` at 2 million cycles:

.. math::

    \frac{\gamma\,\Delta\sigma}{\Delta\sigma_C\,k_s} \left(\frac{N}{2\cdot 10^6}\right)^{1/m} \le 1,
    \qquad k_s = \min\left(1, \left(\frac{25\,\mathrm{mm}}{t}\right)^{0.2}\right)

:math:`N` is the number of seconds in the lifetime, since :math:`\Delta\sigma` is the range for one cycle per second. :math:`\gamma` is ``gamma_fatigue`` of TowerSE, or of FixedBottomSE for a monopile and its tower. It acts on the stress: a factor of 1.265 is one of 2.6 on the life for :math:`m = 4`. The left side is ``constr_fatigue``, and its power :math:`m` is ``damage``. Fore-aft and side-side are separate. The S-N data of the turbine file are not used, because they are not those of welds.

Limits of the method
--------------------

- **Close above rated wind speed** the linear model overestimates loads, because the real pitch angle stays at its limit for part of the time. For the IEA 15 MW turbine, with a rated wind speed of 10.7 m/s, the load ranges at 11 m/s are about 1.5 to 2 times those at the wind speeds around it. A warning names such load cases: choose others.
- The waves of the default options are an example. Give ``wave_heights`` and ``wave_periods`` of the site.
- The load cases are those of normal turbulence. Extreme turbulence and a storm with the turbine parked can be added as ``extreme_cases``, but these have not been compared with OpenFAST.
- Start, stop and faults, pressure of wind and water on the walls, torsion of the tower, and waves that break are left out.
- Accelerations need flexible blades: ``blade_shapes: 4`` and ``multiples: 8``, which takes several times longer.

Derivatives
-----------

Derivatives for walls and diameters, and the mass of the rotor and nacelle, are exact. They leave out how the diameter of the tower changes its shadow on the rotor, up to 3% of the derivative of fatigue on land. Every other design variable, such as the chord or twist of the blade or the height of the tower, needs one more analysis for its derivatives. Loads of stalled blade sections can jump by some 0.05%, so finite differences of the whole model are not reliable with small steps.
