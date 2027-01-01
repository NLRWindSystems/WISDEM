.. _loads_deflections_strains:

-------------------------------
Loads, Deflections, and Strains
-------------------------------

Loads
=====
WISDEM estimates the ultimate loads by running a steady-state CCBlade simulation at rated pitch and rotor speed values and at a wind speed corresponding to the peak of the three-sigma gust for the extreme turbulence model. This approach to estimate loads is known to be somewhat over-conservative, but it is capable of capturing the relative trends and it is suitable to run iterative optimization loop on standard hardware in just a few minutes, offering to the designer the chance of a wide exploration of the solution space.

The blade loads computed with such setup are used to compute blade deflections, strains, buckling margins, and are finally summed together to estimate overall loads at the rotor hub.


Deflections
===========
The loads computed with CCBlade are applied to the beam model of gradframe, which returns the overall blade deflections. From those, the tip deflections are extracted.

The blade is a cantilever of beam elements along its curved reference axis, fixed at the root. The deflections are those in which the deflected blade is in equilibrium with the loads, so that the stiffening from centrifugal forces is included. Shear deformation is neglected.

Natural frequencies are those of small motions about the loaded blade. Their kinetic energy identifies the modes as flapwise, edgewise or torsional, and polynomials are fitted to the bending modes in the form that ElastoDyn of OpenFAST needs.


Loads on the deflected blade
----------------------------
By default CCBlade computes the loads for the blade without deflections. Bending turns the outer blade out of the wind, and twist changes the angle of attack, so that a long flexible blade carries other loads than a stiff one. With

.. code-block:: yaml

    WISDEM:
        RotorSE:
            aeroelastic_deflection: True

CCBlade and a beam model take turns until the shape and the loads of the blade are in balance, usually in 10 to 15 rounds and less than 0.1 s. The structural analysis then uses the loads on this shape, and the tip deflection is the one of this shape. For the design gust this changes the reference turbines as follows:

.. list-table::
   :header-rows: 1

   * - Turbine
     - Tip deflection
     - Flapwise moment at the root
     - Elastic twist of the tip
   * - IEA 3.4 MW
     - 7.8 to 8.4 m
     - 11.2 to 11.1 MNm
     - -0.5 deg
   * - NREL 5 MW
     - 4.5 to 4.5 m
     - 15.9 to 15.8 MNm
     - -0.4 deg
   * - IEA 15 MW
     - 23.3 to 20.8 m
     - 101 to 87 MNm
     - 7.6 deg
   * - IEA 22 MW
     - 31.1 to 28.6 m
     - 174 to 137 MNm
     - 7.2 deg

A positive twist turns the leading edge upwind and lowers the angle of attack.

The beam model (``wisdem/rotorse/deflected_blade.py``) is a cantilever with finite rotations and the full stiffness and inertia matrices of the sections, with the weight, the centrifugal forces, and the pitching moment of the air at the aerodynamic center. All derivatives are analytic. They include the change of the shape by the implicit function theorem.

- The twist depends on the distance between the aerodynamic center and the shear center, which is a few percent of the chord, and on the torsional stiffness. Both come from the shear flow in the skins and webs, see :ref:`precomp`, also if the corrections of PreComp are off. The twist remains the least certain result. For the IEA 15 MW blade at 10 m/s, the section properties of WISDEM give a twist of 5.3 deg and a tip deflection of 11.7 m, and the published ones 3.5 deg and 13.2 m. For the IEA 3.4 MW blade both agree within 0.2 deg and 0.2 m.
- The loads of the hub and the power curve are still those of the blade without deflections, unless the next option is used too.
- The shape is that for a steady wind. A short gust may pass before the blade reaches it.


Power curve and hub loads of the deflected blade
------------------------------------------------
A second option uses the deflected blade for every wind speed of the power curve, and for the loads of the hub in the design gust:

.. code-block:: yaml

    WISDEM:
        RotorSE:
            aeroelastic_performance: True

The rotor speed, the pitch angle, the rated point, the energy yield, and the thrust then belong to the blade in the shape that it takes at that operating point. This shape balances the loads averaged over one revolution. Both options are independent of each other and off by default. They change the reference turbines as follows, with both on for the last column:

.. list-table::
   :header-rows: 1

   * - Turbine
     - Annual energy
     - Rated wind speed
     - Rated thrust
     - Thrust of the hub in the gust
     - Flapwise moment at the root in the gust
   * - IEA 3.4 MW
     - +0.6%
     - 10.2 to 10.2 m/s
     - 0.51 to 0.52 MN
     - 0.77 to 0.77 MN
     - 11.2 to 11.1 MNm
   * - NREL 5 MW
     - -0.1%
     - 12.0 to 12.0 m/s
     - 0.59 to 0.59 MN
     - 1.12 to 1.12 MN
     - 15.9 to 15.8 MNm
   * - IEA 15 MW
     - -0.8%
     - 10.7 to 11.0 m/s
     - 2.46 to 2.14 MN
     - 3.85 to 3.42 MN
     - 101 to 87 MNm
   * - IEA 22 MW
     - -0.7%
     - 11.4 to 12.2 m/s
     - 3.12 to 2.64 MN
     - 5.63 to 4.82 MN
     - 174 to 140 MNm

- Blades that twist toward a lower angle of attack need less pitch above rated wind speed, about 2 to 3 deg less for the IEA 15 MW turbine.
- Peak thrust shaving is a fraction of the largest thrust without shaving. This thrust is that of the deflected blade too, so that the limit is lower, which adds to the higher rated wind speed of the IEA 22 MW turbine.
- The power curve takes 2 to 4 s longer, and its derivatives about 2 s. ``wisdem/rotorse/deflected_rotor.py`` contains the calculation, with analytic derivatives.
- The design of the twist from the angle of attack and the surfaces of the power coefficient for the controller still use the blade without deflections.


Strains
=======
RotorSE estimates the strains in the mid-point of the spar caps and of the trailing edge reinforcements. The strains are computed combining the sectional properties of the wind turbine blade generated by :ref:`precomp` with the flapwise and edgewise loads computed in RotorSE. The strains are computed with the formula from :cite:`Hansen2008`

.. math::
    :label: strain

    \epsilon(x,y) = \frac{M_1}{[EI]_1} y - \frac{M_2}{[EI]_2} x + \frac{N}{[EA]}

The moments :math:`M_1` and :math:`M_2` refer to the principal axes of the section. These turn by 90 degrees where the flapwise and the edgewise stiffness are equal, usually in the inner quarter of the blade. The beam elements have the principal axes of their own mean stiffness, and the moments at their ends are turned into the axes of the section there, so that the strains have no jump at this place.

The options ``spar_cap_ss``, ``spar_cap_ps``, ``te_ss`` and ``te_ps`` of RotorSE name the layers whose strains are wanted. Upper and lower case do not matter. WISDEM gives a warning if the blade does not have such a layer, because the strain is then that at the nose.

Buckling
========

A panel buckling calculation is added to augment the sectional analysis. The constitutive equations for a laminate sequence can be expressed as

.. math::
    :label: constitutive

    \left[\begin{matrix} N \\
    M \end{matrix}\right] = \left[\begin{matrix} A & B \\
    B & D \end{matrix}\right] \left[\begin{matrix} \epsilon^0 \\
    k \end{matrix}\right]

where N and M are the average forces and moments of the laminate per unit length, and :math:`\epsilon^0` and :math:`k` are the mid-plane strains and curvature (see :cite:`Halpin1992`).  The D matrix is a :math:`3 \times 3` matrix of the form (while wind turbine blade cross-sections are not always precisely specially orthotropic they are well approximate as such).

.. math::

    \left[
    \begin{array}{ccc}
        D_{11} & D_{12} & 0 \\
        D_{12} & D_{22} & 0 \\
        0 & 0 & D_{66}
    \end{array}
    \right]


The critical buckling load for long (length greater than twice the width) simply supported panels at a given section is estimated as :cite:`Johnson1994`

.. math::
    N_{cr} = 2 \left(\frac{\pi}{w}\right)^2 \left[  \sqrt{D_{11} D_{22}} + D_{12} + 2 D_{66}\right]

where :math:`w` is the panel width.  If we denote the matrix in the constitutive equation (Equation :eq:`constitutive`) as :math:`S` and its inverse as :math:`S^*`, then :math:`\epsilon_{zz} \approx S^*_{11}N_z`.  This expression ignores laminate shear and bending moment effects (the latter would be zero for a symmetric laminate), a good approximation for slender turbine blades.  At the same time, an effective smeared modulus of elasticity can be computed by integrating across the laminate stack

.. math:: E_{zz} = \frac{1}{\epsilon_{zz} h} \int_{-h/2}^{h/2} \sigma_{zz} dh = \frac{N_z}{ \epsilon_{zz} h}

where :math:`N_z` in this equation is the average force per unit length of the laminate.  Combining these equations yields an estimate for the effective axial modulus of elasticity

.. math:: E_{zz} = \frac{1}{S^*_{11} h}

The critical strain can then be computed as

.. math::
    \epsilon_b = - \frac{N_{cr}}{h \ E_{zz}}

where the negative sign accounts for the fact that the strain is compressive in buckling.


Bibliography
============

.. bibliography:: ../../references.bib
   :filter: docname in docnames
