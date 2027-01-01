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

The circumferential welds of tower and monopile are checked with the recommended practice DNVGL-RP-C203 (2016). Its S-N curves have two slopes, 3 for large and 5 for small stress ranges:

.. math::

    \log N = \log \bar a - m \log\left(\Delta\sigma \left(\frac{t}{25\,\mathrm{mm}}\right)^k\right)

with :math:`t` not below 25 mm. The option ``weld_class`` is the class of the weld: ``D`` (the default) for a butt weld from both sides that is made in a workshop, or ``E`` if it is made on site. They allow 90 and 80 MPa for 2 million cycles. Welds of a monopile below the surface of the water use the curves for sea water, where ``water_environment`` tells if there is cathodic protection (``seawater``, the default) or not (``corrosion``). The S-N data of the turbine file are not used, because they are not those of welds.

The stress range is that of bending times these factors:

- ``gamma_fatigue`` of TowerSE, or of FixedBottomSE for a monopile and its tower. DNV has a factor on the life instead. A factor of 1.265 on the stress is one of 2.0 on the life for the slope 3, and of 3.2 for the slope 5.
- the size effect of the curve
- a stress concentration where the thickness of the wall changes, for walls that are flush on the outside, equation (3.3.5) of DNVGL-RP-C203. A step of 10% in the thickness makes the stress in the thinner wall about 14% larger.
- a stress concentration where the slope of the wall changes, equations (3.3.12) and (3.3.13). A kink of half a degree makes it about 10% larger.

The last two do not apply to the flange between monopile and tower. Misalignment by the fabrication is part of the S-N curves up to 5% of the thickness, and ``misalignment`` can be set to a larger value.

Each wind speed counts with its share of the time, from the Weibull distribution at the site. The damage of a random stress follows from Dirlik's distribution of the stress ranges, and is added for all load cases with Miner's rule. ``rawt.damage`` is the damage in the lifetime. ``rawt.constr_fatigue`` is the stress divided by the one that causes failure at the end of the lifetime, which changes more evenly with the design. Both have the limit 1. Fore-aft and side-side are separate.

Static checks for buckling
--------------------------

The constraints for global and shell buckling use the method of TowerSE or FixedBottomSE, see ``buckling_method`` there. With ``dnvgl`` it is DNVGL-RP-C202: the local strength in column buckling has the hoop stress alone for shells without stiffeners, equations (3.8.8) to (3.8.11), and the length is that above the sea floor, as a cantilever.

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
