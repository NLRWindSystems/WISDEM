.. _precomp:

-------------------------------
PreComp
-------------------------------

PreComp :cite:`Bir2005` implements a modified classic laminate theory combined with a shear-flow approach to estimate equivalent sectional inertial and stiffness properties of slender and hollow composite structures. PreComp requires the geometric description of the blade (chord, twist, section profile shapes, web locations), along with the internal structural layup (laminate schedule, orientation of fibers, laminate material properties). It allows for high-flexibility in the specification of the composite layup both spanwise and chordwise.

PreComp offers the attractive advantages of running almost instantaneously and not requiring sophisticated meshing routines. Since 2026, WISDEM corrects four of its simplifications by default, see :ref:`precomp_corrections`. The option ``precomp_corrections: False`` of RotorSE gives the results of the original PreComp.

Users interested to know more about PreComp should refer to the PreComp User Guide, which is available here `https://www.nrel.gov/docs/fy06osti/38929.pdf <https://www.nrel.gov/docs/fy06osti/38929.pdf>`_.

PreComp should be handled as a preliminary/conceptual design tool. The original version suffers inaccuracies compared to three dimensional finite element models :cite:`precompvs3D`. Users interested in a more accurate tool should consider the framework SONATA :cite:`FEIL2020112755`, an open source framework in Python that meshes the sections of a blade and analyzes them with finite elements.


Code
====

PreComp was originally written in Fortran. WISDEM uses a version in Python, which needs no Fortran compiler. The original source code is kept for reference in ``wisdem/precomp/src/PreCompPy.f90``.

.. list-table::
   :header-rows: 1

   * - File in ``wisdem/precomp``
     - Content
   * - ``precomp.py``
     - Description of the sections of a blade
   * - ``properties.py``
     - Equations of the original PreComp, for one section
   * - ``corrections.py``
     - Lengths of the walls for the corrected properties
   * - ``shear_flow.py``
     - Torsional stiffness, shear center and shear stiffness from the shear flow
   * - ``section_derivatives.py``
     - Properties of all sections of a blade and their analytic derivatives, corrected or not
   * - ``precomp_to_beamdyn.py``
     - 6x6 stiffness and inertia matrices

The OpenMDAO component ``RunPreComp`` in the file ``wisdem/rotorse/rotor_elasticity.py`` runs PreComp for all sections of the blade.


.. _precomp_corrections:

Corrections of the original PreComp
===================================

PreComp describes a section by flat segments along its outer surface. Each segment has the laminate of its sector, a stack of plies. All results are sums over segments and plies. The corrections keep this description, all inputs, and the names, units and signs of all results. They replace simplifications that were reasonable for the thin and small blades of the time, but not for the thick laminates of large ones.

The corrections are on by default. To get the results of the original PreComp, for example to repeat an older study, use

.. code-block:: yaml

    WISDEM:
        RotorSE:
            precomp_corrections: False

Below, :math:`w_i` is the length of segment :math:`i` along the outer surface, :math:`t_k`, :math:`d_k`, :math:`\bar{Q}_k` and :math:`\rho_k` the thickness, the depth of the middle below the outer surface, the axial stiffness and the density of ply :math:`k`, and :math:`x_{ik}, y_{ik}` the position of a ply, with :math:`x` toward the suction side and :math:`y` toward the trailing edge.


1. Lengths of plies and webs
----------------------------

**Original.** Every ply of a segment has the length of the outer surface:

.. math::

    \rho A = \sum_i \sum_k \rho_k\, t_k\, w_i, \qquad
    EA = \sum_i \sum_k \bar{Q}_k\, t_k\, w_i

Webs reach from the outer surface of one side to that of the other.

**Why this is wrong.** The circumference at the depth :math:`d` in a closed convex section is shorter than the outer one by :math:`2 \pi d`. For a root of 5 m diameter with a wall of 0.1 m, the sum above is 2% too high. Webs end at the inner surfaces of the skins. In the original, the ends of the webs lie within the spar caps, and the material there counts twice.

**Corrected.** Where the wall turns by the angle :math:`\theta` between two segments, a ply at the depth :math:`d` loses the length :math:`d \tan(\theta/2)` in each of them. With the turns :math:`\theta_1` and :math:`\theta_2` at both ends of a segment,

.. math::

    w_{ik} = w_i - d_k \left( \tan\frac{\theta_{1}}{2} + \tan\frac{\theta_{2}}{2} \right)

which is the exact length of an offset curve. Concave parts of the wall get longer in the same way. Webs lose the thickness of both skins, and their middle moves by half of the difference of both thicknesses:

.. math::

    h_{web} = h - T_{upper} - T_{lower}, \qquad \Delta x_{web} = \frac{T_{lower} - T_{upper}}{2}

The trailing edge only counts as a turn if the wall continues around it, that is for less than 60 degrees and without a web that closes the trailing edge. At a sharp trailing edge both skins run to the end, as before.

**Effect.** Mass and axial stiffness are lower by 2 to 4% in the inner half of large blades. The mass of the blades falls by 1.5 to 2%.


2. Bending stiffness about the tension center
---------------------------------------------

**Original.** The moments refer to the center of the axial stiffness of the shell *without* the webs, :math:`x_s, y_s`. PreComp calls it the shear center. The distance to the tension center of the whole section appears in the coupling of axial force and bending:

.. math::

    EI_{xx} = \sum_i \sum_k \bar{Q}_k\, t_k\, w_i \left( y_{ik} - y_s \right)^2 + ..., \qquad
    EA\_EI_{xx} = \pm \sum_i \sum_k \bar{Q}_k\, t_k\, w_i \left( y_{ik} - y_s \right)

**Why this is wrong.** These equations are right for their reference point. But everything after PreComp, like the strains, the beam model and the 6x6 matrices, takes the bending stiffnesses as those about the tension center :math:`x_{tc}, y_{tc}`. The 6x6 matrices also contained the coupling, and thus the distance between both centers twice. Where webs carry little load, both centers are close together. But if the webs or the reinforcement at the trailing edge are strong, they are not: for the IEA 22 MW blade the error of the tension center in the 6x6 matrix is up to 0.46 m near the root.

**Corrected.** The reference point is the tension center of the whole section, including webs:

.. math::

    y_{tc} = \frac{1}{EA} \sum_i \sum_k \bar{Q}_k\, t_k\, w_{ik}\, y_{ik}, \qquad
    EI_{xx} = \sum_i \sum_k \bar{Q}_k\, t_k\, w_{ik} \left( y_{ik} - y_{tc} \right)^2 + ...

and accordingly for :math:`EI_{yy}` and :math:`EI_{xy}`. By definition ``EA_EIxx`` and ``EA_EIyy`` are then zero. The position of the tension center itself (``x_tc``, ``y_tc``) only changes through the lengths of correction 1.

**Effect.** Mostly below 1% for the bending stiffness. The matrices for BeamDyn change where webs or the trailing edge are strong.


3. Torsional stiffness and shear center
---------------------------------------

**Original.** The torsional stiffness is that of a single cell, the shell without webs. Without the coupling terms this is the formula of Bredt for the enclosed area :math:`A_m` and the shear stiffness :math:`B_i = \sum_k G_k t_k` of the laminates:

.. math::

    GJ = \frac{4 A_m^2}{\sum_i w_i / B_i}

The shear center is at the center of the axial stiffness of the shell, :math:`x_s, y_s`.

**Why this is wrong.** In a single cell the same shear flow has to pass through the soft panels of the trailing edge as through the nose. In a blade, the webs close stiff cells, which carry most of the torsion. In the outer half of large blades :math:`GJ` was up to 60% too low. The shear center depends on the shear stiffness of the walls, and not on the center of the axial stiffness. A closed nose and webs hold it further forward. It was up to 0.65 m too close to the trailing edge.

**Corrected.** The shear flow in all walls, including webs, is in equilibrium at each joint of two or more segments. For a rotation of one radian per meter,

.. math::

    q_i = g_i \left( u_b - u_a + 2 A_i \right), \qquad g_i = \frac{B_i}{w_i}, \qquad
    \sum_{i \,\in\, joint} \pm q_i = 0, \qquad
    GJ = \sum_i 2 A_i\, q_i

where :math:`u_a, u_b` are the axial displacements (warping) at the ends of a segment and :math:`A_i` is the area that it sweeps around the reference axis. This is a small linear system for each section. It is equal to the usual equations for several cells with the same rotation, without a search for the cells. The shear center is the axis of rotation for which the warping :math:`u` has no resultant axial force and bending moments with the axial stiffness of the walls. With a single cell without webs, :math:`GJ` is Bredt's formula again.

The results keep their names ``GJ``, ``x_sc`` and ``y_sc``. :math:`GJ` no longer depends on the twist of the blade along the span, which was a small term in PreComp. The couplings of torsion with bending and axial force (``EIxx_GJ``, ``EIyy_GJ``, ``EA_GJ``) still are PreComp's for a single cell. They are zero unless the plies are unbalanced, as in blades with bend-twist coupling.

**Effect.** The torsional stiffness mostly rises, and the first torsional frequency by 5 to 16%. The frequencies of bending change by less than 1%.


4. Shear stiffness
------------------

**Original.** PreComp does not estimate the shear stiffness. For the 6x6 matrices, WISDEM guessed it from the other results, :math:`GA = \frac{GJ}{\rho J}\, \frac{EA\; \rho I}{EI}`, with the shear forces at the tension center.

**Why this is wrong.** The guess treats the section like a solid bar of one material. It does not know that webs carry the flapwise, and skins and spar caps the edgewise shear force. The results were between a quarter of the right value and three times this value.

**Corrected.** Shear forces change the bending moments along the span, and thus the axial stress. The shear flow of the walls has to balance this change. With the same linear system as above, its matrix :math:`K`, and the loads :math:`F` on the joints for a unit change of both curvatures,

.. math::

    K u = F, \qquad
    C = F^T u, \qquad
    \left[ \begin{matrix} GA_{flap} & GA_{flap,edge} \\ GA_{flap,edge} & GA_{edge} \end{matrix} \right]
    \sim I\, C^{-1}\, I

where :math:`I` contains the bending stiffnesses about the tension center. The equation compares the strain energy of the shear flow with that of a beam. The results ``GA_flap``, ``GA_edge`` and ``GA_flap_edge`` are new outputs, and act at the shear center.

**Effect.** Only the 6x6 matrices contain the shear stiffness, for example for BeamDyn. The beam model of RotorSE still neglects shear deformation.


Sign of the flap-edge coupling in the 6x6 matrices
--------------------------------------------------

This change applies with and without the corrections, because it concerns the 6x6 matrices of WISDEM and not PreComp. ``EIxy`` is the integral of :math:`E x y`, with :math:`x` toward the suction side and :math:`y` toward the trailing edge. In the axes of BeamDyn, the curvatures cause the strain :math:`\kappa_x y - \kappa_y x`, so that the element in row 4 and column 5 is

.. math::

    K_{45} = - \int E\, x\, y\, dA = - EI_{xy}

about the tension center. Until the end of 2026 the matrices contained :math:`+EI_{xy}`, while the contribution of the position of the tension center, and the inertia matrix, had the right sign. The matrices now agree with finite elements. This only changes results of BeamDyn and those of the options ``aeroelastic_deflection`` and ``aeroelastic_performance``: for the IEA 15 MW blade in the design gust, the twist of the tip is 7.6 instead of 8.2 deg, and its deflection 20.8 instead of 20.2 m. For blades given by their 6x6 matrices (``user_elastic``), ``EIxy`` follows with the same sign.


Comparison with finite elements
-------------------------------

Solid finite elements of the cross section give all 6x6 terms of the same laminates without these simplifications. The table compares 15 sections between root and tip for each of four reference turbines with such a model, with the plies, the webs and the outer shape that PreComp uses. The model was verified against the open source solver ``b3_secfem``, with differences below 0.002%. The numbers are root mean square errors over the span of the original, and with the corrections.

.. list-table:: Root mean square error compared with finite elements, original and corrected
   :header-rows: 1

   * - Property
     - IEA 3.4 MW
     - NREL 5 MW
     - IEA 15 MW
     - IEA 22 MW
   * - Mass
     - 1.9%, **0.5%**
     - 1.9%, **0.4%**
     - 2.4%, **0.6%**
     - 2.3%, **0.6%**
   * - Axial stiffness
     - 1.4%, **0.4%**
     - 0.8%, **0.2%**
     - 1.5%, **0.1%**
     - 1.3%, **0.1%**
   * - Flapwise stiffness
     - 1.3%, **0.1%**
     - 0.8%, **0.2%**
     - 1.4%, **0.1%**
     - 1.2%, **0.1%**
   * - Edgewise stiffness
     - 2.3%, **2.5%** [#mesh]_
     - 0.7%, **0.6%**
     - 2.2%, **0.4%**
     - 1.5%, **0.5%**
   * - Torsional stiffness
     - 36%, **5%**
     - 19%, **1%**
     - 22%, **4%**
     - 17%, **3%**
   * - Flapwise shear stiffness
     - 94%, **5%**
     - 35%, **6%**
     - 66%, **12%**
     - 58%, **6%**
   * - Edgewise shear stiffness
     - 58%, **1%**
     - 67%, **4%**
     - 56%, **2%**
     - 61%, **3%**
   * - Tension center
     - 12, **10** mm [#mesh]_
     - 1.4, **0.5** mm
     - 6.0, **1.1** mm
     - 120, **2.2** mm
   * - Shear center
     - 156, **32** mm
     - 193, **10** mm
     - 374, **60** mm
     - 250, **67** mm

.. [#mesh] One section at 20% of the span has a web at the trailing edge that the finite element mesh could not represent well. The other sections are within about 1% and 2 mm.

The largest remaining errors are 12% for the torsional stiffness, 33% for the flapwise shear stiffness, and 0.14 m for the shear center, each at single sections. They come from walls that are not thin, mostly where thick panels with foam or spar caps meet the webs.


Effect on the reference turbines
--------------------------------

.. list-table:: Results of RotorSE with the original PreComp and with the corrections
   :header-rows: 1

   * - Result
     - IEA 3.4 MW
     - NREL 5 MW
     - IEA 15 MW
     - IEA 22 MW
   * - Blade mass (t)
     - 14.53 to 14.30
     - 16.49 to 16.24
     - 68.23 to 66.92
     - 83.83 to 82.34
   * - Tip deflection in the design gust (m)
     - 7.67 to 7.76
     - 4.45 to 4.48
     - 23.06 to 23.33
     - 30.85 to 31.11
   * - First flapwise frequency (Hz)
     - 0.807 to 0.808
     - 0.951 to 0.956
     - 0.567 to 0.568
     - 0.439 to 0.441
   * - First edgewise frequency (Hz)
     - 1.037 to 1.039
     - 1.076 to 1.080
     - 0.705 to 0.705
     - 0.527 to 0.530
   * - First torsional frequency (Hz)
     - 7.93 to 9.09
     - 8.98 to 10.44
     - 6.47 to 6.76
     - 6.12 to 6.51
   * - Largest strain in the spar cap (microstrain)
     - 3169 to 3192
     - 1855 to 1866
     - 3860 to 3894
     - 4107 to 4141
   * - Cost of energy
     - -0.04%
     - -0.02%
     - -0.02%
     - -0.02%

The energy production, the rated conditions and the thrust do not change, unless the analysis includes the deflection of the blades. The tower is the same, but its second and higher frequencies rise by up to 1% because the rotor is lighter.

Designs that were optimized with the original PreComp may violate a constraint by a small amount now. Strain and tip deflection rise by about 1%.


Comparison with the published blade properties
----------------------------------------------

The published 6x6 matrices of the IEA 3.4 and 15 MW blades come from other tools with more details, like adhesive and the shape of the trailing edge. The torsional stiffness is within 18% of these, except at the tip of the 3.4 MW blade. The shear center is within 0.1 m over most of the span, and for the 15 MW blade up to 0.26 m away from it near the tip.


Limits
------

- Walls are thin. Shear through the thickness of skins is neglected.
- Adhesive, and the details of the laminates at the trailing edge and at the corners of webs, are not modeled.
- The couplings of torsion with bending and axial force are those of PreComp for a single cell. None of the four reference blades has plies that would cause them, so that they have not been compared with finite elements.
- Webs stay perpendicular to the chord, as in PreComp.


Derivatives
===========

All properties have analytic derivatives with respect to the chord, the outer shape, the thickness, position and fiber angle of all layers, the position of the webs, and the properties of the materials, with and without the corrections. Those of the shear flow come from the adjoint method, so that they need no more than a few solutions of the linear system of each section. The tests compare all of them with the complex step method, for sharp and for thick trailing edges.

There are two points without a unique derivative. Where a web passes a point of the airfoil, the sums have a kink, as in the original PreComp. Where the trailing edge turns by 60 degrees, correction 1 begins to count this turn.


Bibliography
============

.. bibliography:: ../../references.bib
   :filter: docname in docnames
