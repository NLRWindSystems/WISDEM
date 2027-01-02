.. _rawt:

RAWT
====

RAWT (Response Amplitude for Wind Turbines) gives the loads of a whole turbine in turbulent wind and waves in the frequency domain: fatigue, largest loads, and accelerations. TowerSE and FixedBottomSE check the tower and monopile with static loads in gusts. RAWT adds the checks that need the dynamic response, in a few seconds and with derivatives for optimizations.

The module is a copy of the repository `RAWT <https://github.com/gbarter/RAWT>`_, where its theory and comparisons with OpenFAST are documented. Changes of the method belong there. Only ``integration.py`` and ``platform_inputs.py`` in ``wisdem/rawt`` belong to WISDEM.

Use
---

Set ``flag: True`` in the block ``RAWT`` of the modeling options. It needs RotorSE, DriveSE and TowerSE, and a turbine file with the gains of the controller. It works for upwind turbines on land, on monopiles and on floating platforms, which also need FloatingSE. Jackets and downwind rotors are not connected.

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
drivetrain   ``lss_fatigue``               life of the main shaft, with ``drivetrain_fatigue: True``
drivetrain   ``bedplate_fatigue``          life of the bedplate, with ``drivetrain_fatigue: True``
blade        ``fatigue``                   life of spar caps and trailing edge, with ``blade_fatigue: True``
floating     ``dynamic_offset``            largest horizontal offset of the platform, relative to the depth of the water
floating     ``dynamic_heel``              largest angle of the platform
floating     ``dynamic_mooring_tension``   largest tension of each line with a safety factor, relative to its breaking load
blade        ``dynamic_tip_deflection``    clearance to the tower in turbulent wind, with ``blade_fatigue: True``
===========  ============================  ==================================================================================

The folder ``examples/20_tower_fatigue`` has optimizations of a tower on land and of a tower with a monopile, and an analysis of a floating turbine. The results are in ``rawt.constr_fatigue``, ``rawt.damage``, ``rawt.constr_stress``, ``rawt.constr_global_buckling``, ``rawt.constr_shell_buckling``, ``rawt.acceleration``, ``rawt.overspeed``, ``rawt.constr_blade_fatigue``, ``rawt.constr_shaft_fatigue``, ``rawt.constr_bedplate_fatigue``, ``rawt.constr_platform_offset``, ``rawt.constr_platform_heel``, ``rawt.constr_mooring_tension`` and ``rawt.tip_deflection_ratio``, with a column for each load case or direction.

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

Blades and drivetrain
---------------------

The options ``blade_fatigue`` and ``drivetrain_fatigue`` in the block ``RAWT`` add these checks. Use them with ``blade_shapes: 4`` and ``multiples: 8``, since the loads have many multiples of the speed of the rotor. An analysis with four wind speeds then takes about 20 seconds.

**Blades.** The strains are those of both spar caps and of both reinforcements of the trailing edge at ``blade_sections``, including the weight of the blade once per revolution. The cycles to failure follow from a linear Goodman relation, in the form of the guideline of Germanischer Lloyd:

.. math::

    N = \left(\frac{T + C - \left|2 \gamma_a M - T + C\right|}{\gamma_b R}\right)^m

with the range :math:`R` and the mean :math:`M` of the strain. :math:`T` and :math:`C` are the strengths ``Xt`` and ``Xc`` of the material over its modulus ``E``, and :math:`m` is its exponent, all from the turbine file. The safety factors are ``gamma_composite_mean`` (:math:`\gamma_a`, 2.205) and ``gamma_composite_range`` (:math:`\gamma_b`, 1.634). Check the strengths in the turbine file first: with an exponent of 10, strengths that are 10% lower mean almost three times the damage. Bolts and laminate of the root, adhesive joints, webs and buckling of panels are not covered.

**Clearance.** ``rawt.tip_deflection`` is the largest deflection of the tip in 10 minutes in any load case, at any azimuth. Most of it is from blades that are not in front of the tower, so it is conservative. It has not been compared with OpenFAST. Extreme turbulence is only included if it is one of the ``extreme_cases``.

**Drivetrain.** The stress in main shaft and bedplate for each load at the hub is from DriveSE's own models (``drivese.lss_load2stress`` and ``drivese.bedplate_load2stress``). The S-N curves are those of DNVGL-RP-C203 in air for ``shaft_class`` (``C``) and ``bedplate_class`` (``D``), with ``gamma_fatigue`` of the block ``RAWT`` on the stress. Stress concentrations at shoulders and bearing seats are not in DriveSE's models, so choose a lower class for them. Bearings and gears are not checked, and starts, stops and faults are left out although they matter for drivetrains.

Floating platforms
------------------

The platform is a rigid body with the members, ballast and moorings of FloatingSE, and the tower bends on top of it. For the VolturnUS-S with the IEA 15 MW turbine, the masses and the displacement are those of FloatingSE, and the periods agree within 2%. Parts of members inside of other members do not count twice. Variable ballast without a given volume is filled until the platform floats at its draft.

- **Waves.** Strip theory with diffraction is the default. It misses a part of the loads in waves on large pontoons and columns. ``panel_method: True`` uses pyHAMS 2 instead, which has to be installed. ``member_end_cd`` and ``member_end_ca`` are the coefficients for the ends of members. Slow drift by forces of second order is left out, so offsets and tensions in storms are too small.
- **Moorings.** ``rawt.loads.tension_max`` is the largest tension at the fairleads in 10 minutes, with the inertia and the drag of the lines. In OpenFAST with MoorDyn the mean tensions of the VolturnUS-S were within 2% of it and the largest within 4%. Each line goes straight from an anchor to the platform. Lines that go slack or snap are not covered.
- **Controller.** The pitch control of a turbine on land can excite the pitch motion of a platform. ROSCO avoids this with a feedback of the motion of the nacelle (``Fl_Mode``), but turbine files have no values for it. With ``nacelle_feedback: True`` (the default) RAWT sets it by the tuning rule of ROSCO. For the VolturnUS-S the gain is -9.4 s, and -9.2 s in its OpenFAST model. ``nacelle_feedback_gain`` sets another one.
- **Unstable platforms.** RAWT warns if the platform is unstable with its controller, and gives the negative damping ratio. The results of this load case then have no meaning. The gains for the speed of the rotor in the turbine file have to be those for the floating turbine: the examples with the NREL 5 MW turbine have the gains for land, and are unstable at some wind speeds above rated.
- **Yaw.** Lines that branch into a bridle (crowfoot) add yaw stiffness, which turbine files cannot describe. Set it with ``platform_yaw_stiffness``. Without it, yaw and roll of the OC3 spar have the same period, and the spar is unstable at most wind speeds.
- **Close to rated wind speed** the turbine changes between torque and pitch control while the platform moves. RAWT adds the loads of both states, and takes the average of their damping. Above rated wind speed the torque control also acts during a part of the time, as in ROSCO with its smoother of the setpoint. For the VolturnUS-S at 10 to 12 m/s, the load ranges at the foot of the tower are 9 to 17% higher than in OpenFAST, and the largest moment 13 to 15%.

Members with a mass given by hand (``mass_user``) give an error message. The inertia of rigid bodies about their own center is left out. All derivatives need one more analysis for each design variable (two for those of the moorings), see `Time and memory`_.

Static checks for buckling
--------------------------

The constraints for global and shell buckling use the method of TowerSE or FixedBottomSE, see ``buckling_method`` there. With ``dnvgl`` it is DNVGL-RP-C202: the local strength in column buckling has the hoop stress alone for shells without stiffeners, equations (3.8.8) to (3.8.11), and the length is that above the sea floor, as a cantilever.

Limits of the method
--------------------

- **Close to rated wind speed** the turbine changes between torque control and pitch control. Such a load case is a mix of two linear models, each with its share of the time. For the IEA 15 MW turbine with rigid blades, the load ranges at the sea floor at 10 to 12 m/s are then 8 to 9% lower than in OpenFAST, as at other wind speeds.
- The waves of the default options are an example. Give ``wave_heights`` and ``wave_periods`` of the site.
- The load cases are those of normal turbulence. Extreme turbulence and a storm with the turbine parked can be added as ``extreme_cases``, but these have not been compared with OpenFAST.
- Start, stop and faults, pressure of wind and water on the walls, torsion of the tower, and waves that break are left out.
- Accelerations need flexible blades: ``blade_shapes: 4`` and ``multiples: 8``, which takes several times longer.

Derivatives
-----------

Derivatives for walls and diameters, and the mass of the rotor and nacelle, are exact for turbines on land and on monopiles. They leave out how the diameter of the tower changes its shadow on the rotor, up to 3% of the derivative of fatigue on land. Every other design variable, such as the chord or twist of the blade or the height of the tower, needs one more analysis for its derivatives. The derivatives of blade and drivetrain results with respect to tower, pile and mass of the nacelle are left out: a tower wall that is 10% thicker changes these results by less than 0.3%. Loads of stalled blade sections can jump by some 0.05%, so finite differences of the whole model are not reliable with small steps.

Time and memory
---------------

Measured on a laptop with an Apple M4 Pro processor in WISDEM, with the options of the examples in ``20_tower_fatigue``, first for one load case at a time, then for ``parallel_cases: 4``. Memory is that of the whole process. Times for derivatives are those of one iteration for walls and diameters, and of each variable for the floating platform.

========================  ===========  ============  ===============  =======================  ===========
Turbine                   Wind speeds  Analysis (s)  Derivatives (s)  For                      Memory (GB)
========================  ===========  ============  ===============  =======================  ===========
3.4 MW on land            6            2.3, 1.4      3.8, 2.4         all walls and diameters  1.2, 2.4
15 MW on a monopile       5            4.2, 2.4      17, 10           all walls and diameters  3.1, 7.6
15 MW on the VolturnUS-S  4            4.0, 2.3      3.5, 1.9         each variable            2.0, 3.3
========================  ===========  ============  ===============  =======================  ===========

An iteration of an optimization takes one analysis, or a few, and all derivatives. To make it shorter:

- Set ``parallel_cases`` in the block ``RAWT`` to 4. The results are exactly the same. More than 4 gain little. Set the environment variable ``OMP_NUM_THREADS`` to 1, so that the libraries for linear algebra do not start further threads. With MPI, keep the product of ``parallel_cases`` and the number of processes below the number of cores.
- Use fewer ``wind_speeds`` during the optimization, and check the result with more of them.
- For floating platforms, set ``strip_length: 5.0`` and ``multiples: 1``, as in the example.
- Leave out ``blade_shapes``, ``blade_fatigue`` and ``drivetrain_fatigue`` if no constraint needs them.
