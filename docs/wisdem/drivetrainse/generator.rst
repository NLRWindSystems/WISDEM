.. _generator_models:

Generator Models
================

The class ``Generator`` in ``drivetrainse/generator.py`` sizes seven kinds of generators with magnetic circuits and with formulas for their structures.  The theory is that of the `GeneratorSE report <https://www.nrel.gov/docs/fy17osti/66462.pdf>`_ with the changes that `Differences to the report`_ lists.  All designs return the masses of the materials, the masses and radii of gyration of rotor and stator, the losses and the efficiency at each speed, and deflections with their limits.  An optimizer can then trade magnets, copper and steel against each other.

These models are for the early sizing of a generator.  They have no finite element analysis of the magnetic field, and no thermal analysis: the user limits the shear stress, the current density and the electrical loading to what the cooling allows, see `Limits of the cooling`_.

Designs
-------

.. list-table::
    :widths: 20 80

    * - ``pmsg_outer``
      - Direct drive, magnets on an outer rotor, coils around single teeth, discs hold rotor and stator
    * - ``pmsg_arms``
      - Direct drive, magnets on an inner rotor, arms hold rotor and stator
    * - ``pmsg_disc``
      - The same with a disc in the middle of the rotor
    * - ``eesg``
      - Direct drive, field winding on an inner rotor, arms hold rotor and stator
    * - ``ms_pmsg``
      - Geared, magnets on an inner rotor for medium speeds, arms and cylinders hold rotor and stator
    * - ``dfig``
      - Geared, doubly fed induction generator
    * - ``scig``
      - Geared, induction generator with a squirrel cage and a converter for the full power

Components
----------

Each design is a set of OpenMDAO components in ``generator_models.py``, which ``Generator`` connects.  This follows the newer `GeneratorSE <https://github.com/NLRWindSystems/GeneratorSE>`_, with formulas where that uses finite elements of the magnetic field (FEMM):

``electromagnetics``
    Winding, flux densities, inductances, voltage and active masses, at the rated speed and power.
``structure``
    Masses and deflections of discs, cylinders or arms.
``totals``
    Masses, radii of gyration and the size that the torque needs.
``performance``
    Currents, losses and efficiency of the finished generator at any speed and power.
``eff``, ``map``
    Efficiencies with converter and transformer, see `Efficiency away from rated conditions`_.
``mofi``, ``gen_cost``, ``constr``
    Moments of inertia, costs and margins to the limits.

A better model of the magnetic field can replace the electromagnetics, and nothing else has to change.  The components have exact derivatives in ``compute_partials``.  Their formulas are written once: ``EquationComponent`` in ``commonse/forward.py`` applies the chain rule to each operation of them.

Method
------

**Field.** The magnets of height :math:`h_m` and the air gap :math:`g` give the flux density above the magnets, and that its fundamental:

.. math::
   B_{pm} = B_r \frac{h_m / \mu_r}{k_C \left(g + h_m / \mu_r\right)} \qquad
   \hat{B}_g = \frac{4}{\pi} B_{pm} \sin \left( \frac{\pi}{2} \frac{b_m}{\tau_p} \right)

The Carter factor :math:`k_C` is for the slots.  The electrically excited generator has the magnetomotive force of the field winding instead, less the share ``saturation_factor`` for the iron, and the induction generators that of the magnetizing current.

**Voltage.** With :math:`N` turns in series per phase, the winding factor :math:`k_w`, the length :math:`l`, the air gap radius :math:`r` and the speed :math:`\omega`, the no-load voltage is

.. math::
   E = \sqrt{2} N k_w l r \omega \hat{B}_g

The number of turns follows from the slots and from ``turns_per_coil``, and the voltage follows from the turns and is proportional to the speed.  Only the stator of the ``dfig`` is on the grid, with a constant voltage and frequency.

**Current.** The current :math:`I` gives the power :math:`P` at each speed:

- ``pmsg_arms``, ``pmsg_disc`` and ``ms_pmsg``: the terminal voltage is as high as :math:`E`.  This needs a reactive current, and is only possible if ``reactance_ratio``, :math:`P X / (3 E^2)`, is below 1.
- ``pmsg_outer``: the current is in phase with :math:`E`, which gives the smallest current, and the result ``terminal_voltage`` is above :math:`E`.
- ``eesg``: the power factor is an input.
- ``dfig`` and ``scig``: the active current and the magnetizing current.  The slip is a result.

**Losses.** These are the copper losses :math:`3 I^2 R`, the iron losses from the specific losses at 1.5 T and 60 Hz,

.. math::
   P_{Fe} = M_{Fe} \left(\frac{B}{1.5}\right)^2 \left(p_h \frac{f}{60} + p_e \left(\frac{f}{60}\right)^2 \right)

and those of the magnets, the excitation, the brushes and stray fields.  The efficiency is :math:`P / (P + P_{loss})`.

**Structure.** The magnetic pressure :math:`\hat{B}_g^2 / (2 \mu_0)` pulls rotor and stator together.  With arms, the radial deflection is that of a ring on elastic arms, and the arms bend under the weight and the torque.  A cylinder on a disc is a cylindrical shell with an elastic support, and the disc is an annular plate that is clamped at the shaft and that the cylinder stiffens at its edge.  The tests compare these formulas with finite elements.  The structures of ``dfig`` and ``scig`` are regressions of the masses of actual machines.

**Torque.** The design can carry the rated torque if ``torque_volume``, :math:`r^2 l`, is at least ``torque_volume_required``, :math:`T / (2 \pi \sigma)`, with the allowable shear stress :math:`\sigma`.  The constraint for this is ``con_torque``.

Limits of the cooling
---------------------

The formulas have no limit for the current by themselves.  An optimizer that only sees costs and voltage then finds a tiny machine with a current that would melt it.  These constraints prevent it, and an optimization should have all of them:

``con_current_density``
    ``current_density_allow`` (``J_allow``) less the current density in the stator conductors at rated power.
``con_electrical_loading``
    ``electrical_loading_allow`` (``A_allow``) less the electrical loading, the current of all conductors per length of the circumference.
``con_torque``
    The size for the torque with the allowable shear stress.

All of them have to be positive.  The defaults of 6 A/mm\ :sup:`2` and 65 kA/m are the limits for cooling with air in `Barter et al. (2023) <https://doi.org/10.1016/j.apenergy.2023.121272>`_.  They are root mean square values, and belong to a machine that uses its material well.  Limit also the flux densities, because the magnetic circuit is linear and does not saturate, and ``reactance_ratio``.

Medium-speed generator
----------------------

``ms_pmsg`` has the layout of the design with the same name in GeneratorSE: magnets on the surface of an inner rotor, a distributed winding, and arms with a cylinder below each yoke.  The published designs of GeneratorSE for 15 to 25 MW have only 5 to 8 t, with currents that no cooling system can handle.  At 15 MW the peak of the current density is 63 A/mm\ :sup:`2` and the root mean square of the electrical loading is 324 kA/m, and the yoke of the stator has 2.8 T.  There are several reasons, which this model does not have:

- The current was a free design variable up to 6000 A, without a constraint on the current density or the electrical loading.  Here the current follows from the power and the voltage, and `Limits of the cooling`_ apply.
- All coils were in series, with at least two turns each, so that only a very small machine could have the voltage of 3.3 kV.  Here ``parallel_paths`` (``a``) divides the winding.  The number of poles has to be a multiple of it.
- The flux density of the iron had no limit.  See the constraints in ``examples/07_generator/ms_pmsg.py``.
- The resistance of the stator was half of the actual one, and so were the copper losses, because the cross section of the conductors was counted twice.
- The mass of the stator iron counted one pole for each pair of poles, which made the mass of the teeth negative.
- The bending stiffness of the arms was too high, by a factor of more than 100 for the thin arms of the published designs, because a division by 12 only applied to one of two terms.

With the dimensions of the published design for 15 MW, this model finds that the machine cannot give that power: ``reactance_ratio`` is 2.8.  The example has 12 t instead, with an efficiency of 98.5% without the converter.

The masses are those of the active parts, arms and cylinders.  Shaft, bearings, cooling system and covers are not part of the model.  Complete water-cooled machines for 500 rpm have about 12.5 t for 3 MW, 18.2 t for 5 MW and 24.9 t for 7 MW according to `ABB <https://library.e.abb.com/public/ec80f83243794ffcbd4dbca813d64eed/Product%20note_Medium%20speed%20PMG%209AKK105541_RevB_EN_lowres.pdf>`_.  Optimized designs of this model for the same ratings have 6.1 t, 8.4 t and 11.1 t at the default limits, and 14.8 t for 7 MW with 3.5 A/mm\ :sup:`2` and 45 kA/m.  Take lower limits, or give the mass with ``generator_mass_user``, for a conservative nacelle mass.

Efficiency away from rated conditions
-------------------------------------

The generator is sized once, for the rated speed and power.  The component ``performance`` takes the finished design, its resistances, inductances and masses of iron, and gives its losses at any other speed and power: the voltage follows the speed, the current follows from power and voltage, the copper losses grow with the square of the current, and the hysteresis and eddy current losses grow with the frequency and its square.  The analysis uses it twice.

``generator_efficiency``
    One efficiency for each speed in ``lss_rpm``.  The power is that of a turbine that keeps its best tip speed ratio, :math:`(\omega / \omega_{rated})^3` of the rated power.
``generator_efficiency_map``
    Efficiencies at each speed for the powers in ``map_load``.  RotorSE takes the efficiency at each wind speed from this map, for the speed and the power that the rotor has there.  This matters where the rotor turns at its smallest speed or at its rated speed below rated power.  The map only depends on the generator, so that it adds no iterations between rotor and generator.

The sweeps of GeneratorSE over the speed keep the rated current and so the rated torque.  They are the powers :math:`\omega / \omega_{rated}` in these terms.

Inputs
------

All of these inputs are in the geometry yaml of the turbine, below ``components: drivetrain: generator``, together with everything else that describes the turbine.  The key ``type`` selects the design there, and the analysis uses the detailed models if ``h_s`` is above zero.  The table has the name of the input in the analysis and the key in the yaml.  The schema of the geometry yaml has the same descriptions, units and defaults, and a test keeps both the same.

.. list-table::
    :header-rows: 1
    :widths: 27 14 10 49

    * - Input
      - Key in the yaml
      - Units
      - Description, and the designs that use it if not all
    * - ``rho_Copper``
      - ``rho_Copper``
      - kg/m^3
      - Density of copper
    * - ``rho_Fe``
      - ``rho_Fe``
      - kg/m^3
      - Density of the magnetic steel
    * - ``rad_ag``
      - ``rad_ag``
      - m
      - Air gap radius
    * - ``len_s``
      - ``len_s``
      - m
      - Length of the stator core
    * - ``h_s``
      - ``h_s``
      - m
      - Height of the stator slots
    * - ``h_w``
      - ``h_w``
      - m
      - Height of the slot wedge
    * - ``mu_0``
      - ``mu_0``
      - H/m
      - Permeability of free space
    * - ``resist_Cu``
      - ``resist_Cu``
      - ohm*m
      - Resistivity of copper at the operating temperature
    * - ``P_Fe0e``
      - ``P_Fe0e``
      - W/kg
      - Specific eddy current loss of the iron at 1.5 T and 60 Hz
    * - ``P_Fe0h``
      - ``P_Fe0h``
      - W/kg
      - Specific hysteresis loss of the iron at 1.5 T and 60 Hz
    * - ``k_fills``
      - ``k_fills``
      -
      - Share of copper in the stator slots
    * - ``n_phases``
      - ``m``
      -
      - Number of phases
    * - ``pole_pairs``
      - ``p``
      -
      - Number of pole pairs
    * - ``slots_per_pole_phase_stator``
      - ``q1``
      -
      - Stator slots per pole and phase (scig, dfig, eesg, pmsg_arms, pmsg_disc, ms_pmsg)
    * - ``slots_per_pole_phase_rotor``
      - ``q2``
      -
      - Rotor slots per pole and phase (scig, dfig)
    * - ``coil_span_stator``
      - ``y_tau_p``
      -
      - Coil span of the stator relative to the pole pitch (scig, dfig, eesg, pmsg_arms, pmsg_disc, ms_pmsg)
    * - ``slot_width_ratio_stator``
      - ``b_s_tau_s``
      -
      - Stator slot width relative to the slot pitch (scig, dfig, eesg, pmsg_arms, pmsg_disc, ms_pmsg)
    * - ``slot_width_ratio_rotor``
      - ``b_r_tau_r``
      -
      - Rotor slot width relative to the slot pitch (scig, dfig)
    * - ``slot_opening_stator``
      - ``b_so``
      - m
      - Width of the opening of the stator slots (scig, dfig, eesg, pmsg_arms, pmsg_disc, ms_pmsg)
    * - ``slot_opening_rotor``
      - ``b_ro``
      - m
      - Width of the opening of the rotor slots (scig, dfig)
    * - ``slot_height_rotor``
      - ``h_r``
      - m
      - Height of the rotor slots (scig, dfig)
    * - ``magnetizing_current``
      - ``I_0``
      - A
      - Magnetizing current (scig, dfig)
    * - ``B_symax``
      - ``B_symax``
      - T
      - Peak flux density in the yokes, which sets their heights (scig, dfig)
    * - ``power_factor``
      - ``cofi``
      -
      - Power factor (scig, eesg)
    * - ``shear_stress_allow``
      - ``sigma``
      - Pa
      - Allowable shear stress in the air gap, from the cooling
    * - ``twist_allow``
      - ``z_allow_deg``
      - deg
      - Allowable twist of rotor and stator
    * - ``current_density_allow``
      - ``J_allow``
      - A/mm^2
      - Allowable current density in the stator conductors, from the cooling
    * - ``electrical_loading_allow``
      - ``A_allow``
      - A/m
      - Allowable electrical loading of the stator, from the cooling
    * - ``C_Cu``
      - ``C_Cu``
      - USD/kg
      - Specific cost of copper
    * - ``C_Fe``
      - ``C_Fe``
      - USD/kg
      - Specific cost of the magnetic steel
    * - ``C_Fes``
      - ``C_Fes``
      - USD/kg
      - Specific cost of the structural steel
    * - ``C_PM``
      - ``C_PM``
      - USD/kg
      - Specific cost of the magnets
    * - ``grid_frequency``
      - ``freq``
      - Hz
      - Grid frequency, that of the stator of the DFIG (dfig)
    * - ``slip_max``
      - ``S_Nmax``
      -
      - Slip at the highest speed, which sets the turns ratio of rotor and stator (dfig)
    * - ``coil_span_rotor``
      - ``y_tau_pr``
      -
      - Coil span of the rotor relative to the pole pitch (dfig)
    * - ``k_fillr``
      - ``k_fillr``
      -
      - Share of copper in the rotor slots (dfig, eesg)
    * - ``turns_per_coil``
      - ``N_c``
      -
      - Turns of each stator coil (eesg, pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``h_yr``
      - ``h_yr``
      - m
      - Height of the rotor yoke (eesg, pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``h_ys``
      - ``h_ys``
      - m
      - Height of the stator yoke (eesg, pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``saturation_factor``
      - ``k_s``
      -
      - Share of the magnetomotive force lost in saturated iron (eesg)
    * - ``field_current``
      - ``I_f``
      - A
      - Excitation current (eesg)
    * - ``field_turns``
      - ``N_f``
      -
      - Turns of the field winding per pole (eesg)
    * - ``rho_Fes``
      - ``rho_Fes``
      - kg/m^3
      - Density of the structural steel (eesg, pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``tilt_transport``
      - ``phi``
      - deg
      - Angle of the axis to the horizontal for the deflections by weight (eesg, pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``n_arms_stator``
      - ``n_s``
      -
      - Number of stator arms in each of the two planes (eesg, pmsg_arms, pmsg_disc, ms_pmsg)
    * - ``arm_width_stator``
      - ``b_st``
      - m
      - Circumferential width of the stator arms (eesg, pmsg_arms, pmsg_disc, ms_pmsg)
    * - ``arm_depth_stator``
      - ``d_s``
      - m
      - Axial depth of the stator arms (eesg, pmsg_arms, pmsg_disc, ms_pmsg)
    * - ``arm_thickness_stator``
      - ``t_ws``
      - m
      - Wall thickness of the stator arms (eesg, pmsg_arms, pmsg_disc, ms_pmsg)
    * - ``n_arms_rotor``
      - ``n_r``
      -
      - Number of rotor arms (eesg, pmsg_arms, ms_pmsg)
    * - ``arm_width_rotor``
      - ``b_arm``
      - m
      - Circumferential width of the rotor arms (eesg, pmsg_arms, ms_pmsg)
    * - ``arm_depth_rotor``
      - ``d_r``
      - m
      - Axial depth of the rotor arms (eesg, pmsg_arms, ms_pmsg)
    * - ``arm_thickness_rotor``
      - ``t_wr``
      - m
      - Wall thickness of the rotor arms (eesg, pmsg_arms, ms_pmsg)
    * - ``k_fes``
      - ``k_fes``
      -
      - Share of iron in the length of the stator laminations (pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``B_r``
      - ``B_r``
      - T
      - Remanent flux density of the magnets (pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``mu_r``
      - ``mu_r``
      -
      - Relative permeability of the magnets (pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``h_m``
      - ``h_m``
      - m
      - Height of the magnets (pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``ratio_mw2pp``
      - ``ratio_mw2pp``
      -
      - Magnet width relative to the pole pitch (pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``rho_PM``
      - ``rho_PM``
      - kg/m^3
      - Density of the magnets (pmsg_arms, pmsg_disc, ms_pmsg, pmsg_outer)
    * - ``disc_thickness_rotor``
      - ``t_d``
      - m
      - Thickness of the rotor disc (pmsg_disc)
    * - ``len_ag``
      - ``g``
      - m
      - Length of the air gap (ms_pmsg)
    * - ``parallel_paths``
      - ``a``
      -
      - Parallel paths of each stator phase, a divisor of the number of poles (ms_pmsg)
    * - ``cylinder_thickness_rotor``
      - ``h_sr``
      - m
      - Thickness of the structural cylinder of the rotor (ms_pmsg, pmsg_outer)
    * - ``cylinder_thickness_stator``
      - ``h_ss``
      - m
      - Thickness of the structural cylinder of the stator (ms_pmsg, pmsg_outer)
    * - ``radial_allow_percent``
      - ``u_allow_pcent``
      -
      - Allowable radial deflection in percent of the air gap (ms_pmsg, pmsg_outer)
    * - ``axial_allow_percent``
      - ``y_allow_pcent``
      -
      - Allowable axial deflection in percent of the length (ms_pmsg, pmsg_outer)
    * - ``slot_pole_numerator``
      - ``b``
      -
      - Slots per pole and phase of a fractional slot winding, numerator (pmsg_outer)
    * - ``slot_pole_denominator``
      - ``c``
      -
      - Slots per pole and phase of a fractional slot winding, denominator (pmsg_outer)
    * - ``slot_opening_height``
      - ``h_0``
      - m
      - Height of the opening of the stator slots (pmsg_outer)
    * - ``current_density_design``
      - ``J_s``
      - A/mm^2
      - Current density in the stator conductors at rated power, which sets their size (pmsg_outer)
    * - ``B_tmax``
      - ``B_tmax``
      - T
      - Peak flux density in the stator teeth, which sets their width (pmsg_outer)
    * - ``disc_thickness_rotor``
      - ``t_r``
      - m
      - Thickness of the rotor disc (pmsg_outer)
    * - ``disc_thickness_stator``
      - ``t_s``
      - m
      - Thickness of the stator disc (pmsg_outer)

Older files may have two other keys.  ``tau_p``, the pole pitch, was an input of ``pmsg_arms``, ``pmsg_disc`` and ``eesg``, whose number of poles was rounded; now ``p`` is the input.  The height of the rotor slots of ``dfig`` and ``scig`` was ``h_0``, which is something else for ``pmsg_outer``; now it is ``h_r``.  WISDEM converts both with a warning.  The voltage ``E_p`` of ``pmsg_outer`` is a result now.

Optimization and whole numbers
------------------------------

The scripts in ``examples/07_generator`` have one example of each design, see :ref:`generator_tutorial-label`.  The components have exact derivatives for all inputs but the discrete ones, see :ref:`derivatives`.

Some quantities have to be whole numbers.  The components never round them, because the gradient would vanish.  There are two kinds:

- *Numbers with a meaning in between*, which are ordinary inputs with derivatives: pole pairs, turns per coil, turns of the field winding, and arms.  Optimize them as fractions first.  Then fix each one at the whole number below and above, optimize the others again and keep the better design.  The function ``optimize_whole_numbers`` in ``wisdem/optimization_drivers/whole_numbers.py`` does this with gradients only.  In the examples it changes the cost by less than 0.2%.
- *Choices*, which are discrete inputs without derivatives: phases, slots per pole and phase, parallel paths, and the fraction ``b / c`` of windings with coils around single teeth.  Run one optimization for each reasonable choice.  There are few of them.

A winding with ``b / c`` slots per pole and phase needs a number of pole pairs that fits to it: 2/5, with 12 slots for 10 poles, repeats after 5 pole pairs, so that the step of the pole pairs is 5.

.. _Differences to the report:

Differences to the report
-------------------------

Earlier versions of WISDEM followed the report and an older code.  These points are different now:

- Currents and losses at each speed are for the power at that speed.  They were for the rated power at all speeds.
- The converter and the transformer have the losses of the actual power.  Theirs were those of the speed ratio.
- The copper losses use the root mean square of the current in all designs, and the same current as the current density and the electrical loading.
- The active length is the length of the core for all results.
- ``pmsg_outer``: the flux in the yokes and the width of the teeth are for the actual pole and slot pitch; the voltage is the no-load voltage; the slots follow from the width of the teeth; the deflection of the bedplate is counted once; the yoke of the rotor turns with its field and has no iron losses.
- ``eesg``: the current follows from the voltage, and the excitation power from the resistance of the field winding.
- ``dfig``: the grid sets the voltage and the frequency, the rotor winding carries the magnetizing current, and the input for the rotor slots per pole is used.
- ``dfig`` and ``scig``: the copper mass and the resistance of the stator are twice as high, because the length of the wire was divided by the two parallel paths although the cross section was that of both.
- ``scig``: the slip is a result, the frequency follows the speed, and the rotor has two end rings.
- The deflections of discs and cylinders are the solutions of the plate and shell equations, with the correct constant of Roark's tables for the weight of the disc.
- Numbers of poles, turns and arms are not rounded inside of the models.
- The moments of inertia use the radii of the actual parts.  They were those of a solid cylinder with the outer radius.

Reference
---------

.. automodule:: wisdem.drivetrainse.generator_models
    :members:

.. autoclass:: wisdem.drivetrainse.generator.EfficiencyMap

.. autofunction:: wisdem.optimization_drivers.whole_numbers.optimize_whole_numbers
