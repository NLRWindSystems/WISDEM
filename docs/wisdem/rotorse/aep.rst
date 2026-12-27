
.. _aep:

-------------------------------
Regulation trajectory and AEP
-------------------------------

A conventional variable-speed variable-pitch turbine features four regions I, II, III, and IV, plus an intermediate region II1/2:

1. Region I: the turbine does not generate any power since the wind is below the cut-in speed, which is usually set at 3 or 4 m/s.
2. Region II: the turbines operates at its specified tip-speed ratio until either rated power or the maximum rotation speed is reached
3. Region II1/2: if the maximum rotor speed is reached before rated power, the turbine maintains its rotor speed, therefore reducing the tip speed ratio, and pitches to maximize the power coefficient
4. Region III: the blades are pitched and the turbine generates its nameplate power at constant rotor speed and generator torque.
5. Region IV: the wind is beyond cut out speed, the turbine is shutdown, and no power is generated.

WISDEM implements this regulation trajectory by running multiple instances of :ref:`ccblade`. The rotor speed follows from the wind speed, and the pitch angle from an equation:

- Region II: the pitch angle is constant, with the value of ``fine_pitch`` in the ``control`` section of the geometry file, or of ``min_pitch_limit`` if there is no ``fine_pitch``.
- Region II1/2, and below it wherever the minimum rotor speed prevents the optimal tip speed ratio: the pitch angle gives the maximum power, where the derivative of the power with respect to the pitch angle is zero. The maximum is first looked for in the whole range of pitch angles, because there can be more than one. The range starts at ``min_pitch_limit``, the smallest pitch angle that the turbine can have. The option ``fix_pitch_regI12`` keeps the pitch angle constant at the minimum rotor speed instead.
- Rated wind speed: the electrical power reaches rated power.
- Region III: the pitch angle keeps the power at rated power.

These equations are solved with Newton's method between bounds, with the derivatives of CCBlade. The derivatives of the results with respect to the design follow from the same equations, without solving them again for every design variable.

With the option ``regulation_reg_III`` set to ``False`` the pitch angles in region III are not computed and constant power is adopted. The disadvantage of this approach is that the regulation trajectory in terms of pitch angle in region III is not available.


Once the regulation trajectory is completed, the annual energy production (AEP) (in kWh) is calculated as

.. math::
    AEP = 8760\ loss \int_{V_{in}}^{V_{out}} P(V) f(V) dV

where P is in Watts, loss is the drivetrain efficiency, and f(V) is a probability density function for the site.

Peak shaving
============

The thrust can be limited with the input ``peak_thrust_shaving``, a fraction of the thrust that the turbine has without the limit, where it reaches rated power with the blades at the pitch angle of region II. ROSCO uses the same reference. The geometry file sets it in the ``control`` section, and a value of 1 means no limit. Where the thrust would exceed the limit, the blades pitch until it is at the limit. The rotor then has less power at these wind speeds, and reaches rated power at a higher wind speed. Without a limit, the thrust at rated power can change suddenly in an optimization when rated power moves from below to above the wind speed at which the rotor speed reaches its limit, because only above it the blades pitch for the most power. An analysis stops with an error if the limit is so low that the rotor does not reach rated power.
