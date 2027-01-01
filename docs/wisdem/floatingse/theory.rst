.. _theory-label:

Theory
======

Design Load Cases (DLCs)
------------------------

The user must specify the metocean conditions that drive the wind and
wave loads upon the floating substructure. *FloatingSE* currently only
uses the single load case of maximum thrust coincident with maximum wave
loading to drive the substructure design. The assumption is that this
load case would be the driver for substructure sizing and stability.
Ideally, multiple DLCs and metocean conditions would be used for design
optimization. The capability to optimize over multiple DLCs will be
added to future versions of the model. By not currently including a
formal set of IEC DLCs, the conceptual designs derived in this work
should be considered preliminary and subject to extensive revision once
other load cases, and higher-fidelity analysis, is brought to bear.

Load Path
---------

As with other WISDEM models, the primary simplification in *FloatingSE*
is the treatment of all loads as pseudo-static. This approximation
significantly reduces computational time and resources, since an
accurate calculation of dynamic loads requires more sophisticated
numerical tools and simulations. However, dynamic effects can still
dominate drive component sizing for floating platforms, thus the static
loading assumption gives a rough approximation of the total loading.
Furthermore, fatigue effects and structural lifetime estimates are also
excluded for now, but could be incorporated in future developments.

A floating wind turbine undergoes loading from a number of sources. The
primary loading source for the tower comes from the aerodynamic loads
induced by the rotor. The substructure must resist the combination of
both rotor loads and hydrodynamics loads, with the latter becoming more
and more important as water depth and wave heights increase.
*FloatingSE*, together with other WISDEM modules, accounts for these two
dominant load sources, as well as the self-loading of gravity loads.
Other sources of loading, such as installation loads, accidental loads,
vortex-induced vibrations, ice, and seismic loads are ignored.

Wind and Wave Loads
~~~~~~~~~~~~~~~~~~~

Wind drag loads are applied to the tower body and the upper part of the
substructure that extends above the waterline. They are not applied to
connecting truss members that may be part of the substructure geometry.
These drag loads are computed assuming the tower and columns are smooth
circular cross-sections and that the drag coefficient can be selected as
a function of the flow Reynolds number :cite:`Roshko`. The aerodynamic drag force is a
function of height, since the wind profile and cross-sectional geometry
varies along that dimension. For the wind profile, the standard
power-law scaling is used,

.. math:: U_a(z) = U_{ref}\left(\frac{z}{z_{ref}}\right)^{\alpha}\quad,

where :math:`U_a(z)` is the wind velocity as a function of height,
:math:`U_{ref}` is a reference wind speed measured at a reference
height, :math:`z_{ref}`, and :math:`\alpha` is the shear exponent used
in the power-law approximation of wind profiles. The wind profile then
feeds the aerodynamic drag, Reynolds number, and drag coefficient,

.. math::

   \label{eqn:drag}
     dF(z) = \frac{1}{2} \rho_a U_a^2(z) d(z) c_d(Re) dz;\qquad
     Re_d = \frac{\rho_a U_a(z) d(z)}{\mu_a}\quad,

where :math:`Re_d` is the Reynolds number based on diameter,
:math:`\rho_a` and :math:`\mu_a` are the density and viscosity of air,
:math:`d(z)` is the diameter of the column as a function of height,
:math:`c_d` is the 2-D drag coefficient, and :math:`dF(z)` is the force
per unit length in the z-direction.

Wave drag loads arise from similar processes, but are computed using
Morison’s equation, a semi-empirical expression that predicts the total
hydrodynamic loads. It is comprised of two components, one for viscous
drag contributions and another for inertial effects (which includes
incident, diffracted, and radiated wave effects). For flow past
structures with circular cross sections, Morison’s equation for force
per unit length (:math:`dF(z)`) takes the form,

.. math::

   \label{eqn:morison}
     dF(z) = \frac{\pi d^2(z)}{4} \rho_w C_m \dot{U}_w(z)dz + \frac{1}{2} \rho_w U_w^2(z) d(z) c_d(Re)dz\quad,

where :math:`C_m = 1 + C_a` is the inertia coefficient with the added mass
coefficient :math:`C_a` (``Ca`` in the windIO file, with the default
:math:`C_a=1`, so that :math:`C_m=2`), :math:`U_w(z)` is the current speed as a function of
height, :math:`\dot{U}_w(z)` is the acceleration as a function of
height, and the Reynolds number is computed by substituting in the
appropriate properties for water,

.. math:: Re_d = \frac{\rho_w U_w(z) d(z)}{\mu_w}\quad.

To compute Morison’s equation, expressions for local fluid velocity and
acceleration are required. Wave particle velocity (not the same as the
bulk velocity of the wave) is assumed to follow linear (Airy) wave
theory

.. math::

   \label{eqn:Uwave}
   U_w(z) = a\omega\frac{\cosh\left[\kappa\left(z + D \right)\right]}{\sinh\left(\kappa D\right)}\cosh\left(\kappa x -
     \omega t\right);
   \qquad \omega=\frac{2\pi}{T} = \sqrt{ g \kappa \tanh\left(\kappa
       D\right) } \quad,

where :math:`\omega` is the circular frequency, :math:`T` is the wave
period, :math:`a` is the wave amplitude (half of the significant wave
height), :math:`D` is the total water depth, :math:`g` is the
acceleration of gravity, and :math:`\kappa` is the wave number
numerically computed from the dispersion relationship given as the last
expression in Equation [eqn:Uwave]. Note that the horizontal particle
velocity varies in time and space (by the :math:`\kappa x - \omega t`)
term. Thus, the individual particles in the wave are also accelerating
at different rates,

.. math::

   \label{eqn:Awave}
   \dot{U}_w(z) = a\omega^2\frac{\cosh\left[\kappa\left(z + D \right)\right]}{\sinh\left(\kappa D\right)}\sinh\left(\kappa x -
     \omega t\right)\quad.

For simplicity, *FloatingSE* only considers the maximum velocity and
acceleration at a given height, and makes a conservative assumption that
they are concurrent in time and space. This essentially means ignoring
the :math:`\kappa x - \omega t` term, since the maximum of any
hyperbolic sine or cosine term is one.

Rotor Nacelle Assembly (RNA) Loads
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From a quasi-steady-state point of view, the RNA loads reduce to three
forces and three moments along the main coordinate axes :cite:`JacketSE`. The thrust is
the biggest force responsible for the bending moment distribution along
the tower and loads on the substructure. There is the additional effect
of the gravitational load caused by the offset of the RNA center of mass
from the tower centerline. This effect is more pronounced for downwind
turbines than upwind turbines, but is included regardless. *FloatingSE*
does not compute the force and moment components directly, but rather
accepts them as inputs from other WISDEM modules or from the user
directly.

Structural Analysis
-------------------

The analysis tool, `gradframe <https://github.com/gbarter/gradframe>`_, computes the static deflections,
reactions, internal element forces, natural frequencies, and modal
shapes of frames of beams by finite elements, with elastic and geometric
stiffness, and their derivatives. The integration of all loads
happens within gradframe, where the whole floating turbine load path,
from the rotor to the keel of the substructure, is modeled with
Timoshenko frame elements :cite:`timoshenko`.

Discretization
~~~~~~~~~~~~~~

For the finite element structural analysis of the substructure, the
discretization of the members into a handful of sections is still
too coarse to capture the appropriate physics. Every member of the
platform, whether column or pontoon, is therefore divided into several
beam elements per section. The modeling option ``n_refine`` sets their
number, which is 2 by default. Additional nodes lie at bulkheads and at
the joints with other members. The parts of a member that lie inside of
another one at a joint are represented by stiff and nearly massless
elements. The sectional and nodal variables are re-sampled at
this finer spacing. These additional discretization points give greater
resolution of internal forces. Frame elements are
described by their cross sectional properties (area, moments of inertia,
modulus of elasticity, and mass density) and starting and ending nodes.
It is assumed that the permanent or variable ballast and bulkheads are
not load-bearing, so the cross section properties are those of the
shell, for both circular and rectangular members. However, the material mass density of the frame element is scaled
to reflect the true mass of the whole section, including ballast, to
ensure that gravity loads are captured correctly.

For the tubular cross sections, the critical properties needed by
gradframe given user inputs of diameter, :math:`d`, and tube (or wall)
thickness, :math:`t`, are,

.. math::

   \begin{aligned}
     \textrm{Outer radius, } r_o &= d/2\\
     \textrm{Inner radius, } r_i &= r_o - t\\
     \textrm{Material area, } A &= \pi \left( r_o^2 - r_i^2 \right)\\
     \textrm{Bending second moment of area, } I_{xx} &= I_{yy} = \frac{\pi}{4}\left( r_o^4 - r_i^4 \right)\\
     \textrm{Torsion second moment of area, } I_{zz} &= J_0 = I_{xx} + I_{yy}\\
     \textrm{Shear area, } A_{s} &= A / \left[ 1.124235 + 0.055610\left(\frac{r_i}{r_o}\right) +
              1.097134\left(\frac{r_i}{r_o}\right)^2 - 0.630057\left(\frac{r_i}{r_o}\right)^3 \right]\\
     \textrm{Bending modulus, } S &= I_{xx} / r_o \\
     \textrm{Torsion modulus (shear constant), } C &= I_{zz} / r_o\end{aligned}

Note that the shear area expression is an empirical relationship as
opposed to an analytical expression.


.. _fig_frameCS:
.. figure::  /images/floatingse/frameCS.*
    :width: 40%
    :align: center

    Coordinate system for frame element forces.


Loads
~~~~~

All of the loads described above are integrated together within
gradframe. These loads include,

-  Rotor-nacelle-assembly loads (thrust, moments, etc)

-  Mooring line force

-  Wind and wave loading

-  Gravity loads (weight distribution)

-  Hydrostatic pressure loads, including buoyancy

The forces, moments, and mass properties of the rotor-nacelle assembly
(RNA) are inputs to *FloatingSE* (mass properties are assumed to be
relative to the tower top position). It assumed that the RNA is a rigid
body with respect to the tower modes and the mass properties, forces,
and moments, are applied to the corresponding node in the model. The
forces along each mooring line are applied to the connection point nodes
on the structure. The wind and wave forces per unit length in Equations
[eqn:drag] and [eqn:morison] are applied as trapezoidally varying loads
along the column elements. Other loads applied to the structure include
the gravity loads, and the buoyancy acting on the submerged elements.

Boundary Conditions
~~~~~~~~~~~~~~~~~~~

A floating platform has no supports. Its loads are therefore first brought into
balance: the position of the platform under the loads of the turbine comes from the static
equilibrium (see :ref:`static-label`), and the weight, the buoyancy, the forces of the mooring lines and the
turbine loads act on the frame as they are in that position, in directions that turn with the
platform. The variable ballast and the rigid bodies are masses in the frame. The
largest wind and wave loads on the members are not part of the equilibrium. They
accelerate the platform, and the inertia of all masses balances them (inertia
relief). One node is held to take out the rigid motions of the frame, and its reaction is zero.

Tower Loads
~~~~~~~~~~~

The tower leans with the platform, so that the weights of the RNA and of the tower itself bend it. The
stresses and the buckling of the tower of a floating turbine are therefore computed after the
equilibrium, with the angles of the platform (``towerse_heel.post``), and the constraints of the tower
use them. The loads of the wind keep their directions, as in the equilibrium. The results in
``towerse.post`` are those of an upright tower.

The equilibrium does not depend on the loads of the leaning tower: it uses the wind loads, and the
weights in the turned position. It leaves out that the tower bends a little more when it leans.
In the examples with a heel of 6 to 10 degrees, the bending moment at the tower base is 30 to 70% larger
than that of an upright tower.

Tower Modes
~~~~~~~~~~~

The frequencies and mode shapes of the tower are those of a tower on the floating
platform. The platform is a rigid mass at the tower base, with its matrix of added mass, and with
the stiffness of buoyancy, weight and mooring lines, including the coupling between the six motions. The RNA is a rigid
mass at the tower top. The modes in which the turbine moves as a rigid body are
recognized by their small strain energy and left out; their periods are
computed separately, see :ref:`hydrodynamic-label`. The kinetic
energy of the others identifies them as fore-aft, side-side or torsional.
Before polynomials are fitted to the mode shapes, the motion of the tower
base is taken out, in the form that ElastoDyn of OpenFAST needs.

The weight of the tower and the RNA only influences the modes if the option
``geom`` for geometric stiffness is set.

Outputs
~~~~~~~

Structural analysis outputs include mass properties of the structure,
member stresses, and summary forces and moments on the body. Mass
properties include the total mass of the floating turbine and the mass
of the substructure itself. The calculations also allow for easy
computation of the center of mass of the structure (not accounting for
variable ballast) and the center of buoyancy (centroid of the submerged
volume). The first two natural frequencies of the tower are also
computed to compare against the range of standard wave frequencies and
rotor passing frequencies (1P and 3P). Finally, the axial and shear forces within each frame
element are extracted and converted to stresses using cross-sectional
properties. These element member follow the sign convention in :numref:`fig_frameCS`,

.. math::

   \begin{aligned}
     \sigma_z &= \frac{N_z}{A} - \frac{\sqrt{M_x^2 + M_y^2}}{S}\\
     \tau_{z\theta} &= \frac{T_z}{C} + \frac{\sqrt{V_x^2 + V_y^2}}{A_s}\end{aligned}

where :math:`N` is the axial force (tension or compression), :math:`T`
is the torsional moment, :math:`V` is the shear force, :math:`M` is the
bending moment, :math:`\sigma_z` is the axial stress, and
:math:`\tau_{z\theta}` is the shear stress across axial and hoop
principle directions.

Hoop stress of the tower is estimated from the dynamic pressure of the
wind loads using the Eurocode method :cite:`Eurocode`. Hoop stress of the submerged
columns is determined using the dynamic and static pressure heads of the
water.

.. math::

   \begin{aligned}
     \sigma_{\theta,Euro} &= k_w q_{max} \frac{d-t}{2t};\qquad q_{max} =
                            \frac{1}{2}\rho_a U_a^2\\
     \sigma_{\theta,hydro} &= \left(q_{max}+p_{hydro}\right) \frac{d-t}{2t};\qquad q_{max} =
                             \frac{1}{2}\rho_w U_w^2\\
     p_{hydro} &= \rho_w g \left( a\frac{\cosh\left[\kappa\left(z + D \right)\right]}{\cosh\left(\kappa D\right)} - z\right)\end{aligned}

where :math:`\sigma_{\theta}` is the hoop stress, :math:`q_{max}` is the
maximum dynamic pressure on a cross-section, and :math:`p_{hydro}` is
the hydrostatic pressure with contributions from wave motion and the
static head. In the Eurocode method, :math:`k_w` is the dynamic pressure
factor for hoop stress calculation using cylinder dimensions and an
external pressure buckling factor. Note that the argument, :math:`(z)`,
was dropped from many of the terms without losing generality.

Code Compliance as Utilizations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Once the stress components of all structural members are computed, they
are compared against design code standards for compliance, and serve as
design constraints when conducting optimization. Multiple code standards
are used across all components. For all columns, the tower, and
substructure pontoons, stress components (axial, shear, and hoop) are
combined into a von Mises, equivalent, stress,

.. math::

   \sigma_{vm} = \sqrt{\sigma_a^2 + \sigma_{\theta}^2 -
       \sigma_a\sigma_{\theta} + 3\tau_{a\theta}^2}

where :math:`\sigma_{vm}` is the von Mises stress, :math:`\sigma_a` is
the axial stress, :math:`\tau_{a\theta}` is the shear stress across
axial and hoop principle directions. and :math:`\sigma_{\theta}` is
chosen as the relevant hoop stress. The von Mises stress is compared
against the yield stress, :math:`\sigma_y`, and a safety factor as a
utilization criterion.

Shell buckling and global buckling of members with circular cross sections, including the
tower, are evaluated with the DNVGL method for cylindrical shells. The length of
the shell between supports is the distance between ring stiffeners, or the length of the beam element if that is
shorter. The length for global buckling is that of the member outside of joints, and twice that length if one of its
ends is free. Members with rectangular cross sections are evaluated with
the yield criterion and the global buckling criterion of the Eurocode
:cite:`Eurocode`. Shell buckling is not evaluated for them.

The utilizations of the stiff elements inside of joints are set to zero, because
they do not represent real structure.

Mooring Lines
-------------

The quasi-steady mooring system analysis is handled by
:doc:`MoorPy </wisdem/moorpy/index>`. The nodes and lines of the windIO file become the points and
lines of one MoorPy system without simplification: lines can have several segments, joined at nodes with clump weights or
floats, and they do not need to be equal or symmetric. The modeling option
``symmetric_moorings`` only decides whether all lines share one design variable for the length and one for the diameter.

The properties of the lines come from the library of MoorPy as functions of the diameter and the material
(chain with and without studs, polyester, nylon and wire ropes): minimum breaking load,
mass per length, axial stiffness and cost. The type
``custom`` takes these values from the windIO file. Materials that MoorPy does not know give an error.

The largest loads of lines and anchors are those of two kinds of prescribed positions of the platform: the largest
allowed offset, at :math:`5^{\circ}` increments around the unit circle, and the survival angle of heel.
Anchors of the types ``drag_embedment``, ``plate``, ``suction``, ``sepla`` and ``gravity`` are sized for these loads with the relations of MoorPy,
for the soil of the modeling option ``soil_type``. Not every anchor can be sized for every soil, and other
combinations give an error. The type ``custom`` takes the cost and mass of an anchor from the
user. The constraints on the anchors compare the same loads with the maximum loads that the user allows. Drag
embedment anchors that are not custom are not allowed to carry any vertical load.

The model is evaluated with real numbers only, so that its derivatives come from finite differences, see :ref:`derivatives`.


.. _static-label:

Hydrostatic Stability
---------------------

Neutral Buoyancy
~~~~~~~~~~~~~~~~

Any floating body requires enough water displacement to create
sufficient buoyancy force such that the body stays afloat in the most
extreme loading and environmental conditions. This level of displacement
would otherwise be overkill for more benign loading conditions. Since a
floating turbine is designed for a constant hub height, variable amounts
of ballast are required to maintain a neutrally buoyant system for all
operating conditions. The variable ballast is simply ocean water that is
pulled in or pumped out of holding areas within the substructure
columns.

In *FloatingSE*, the variable ballast water mass is calculated as the
difference between the total mass of displaced water and the total mass
of the floating turbine and the vertical pull of the mooring lines. The members with variable ballast
share it in proportion to their capacity. Within a member, the spaces
for variable ballast fill up one after the other, starting at its first joint. Once this
is determined, the final center of mass of the system can be determined.

Static Equilibrium
~~~~~~~~~~~~~~~~~~

The position of the platform under the loads of the turbine is the one in which all forces and moments are in balance,

.. math::

   {\mathbf{F}}_{moor}({\mathbf{x}}) + {\mathbf{F}}_{buoyancy}({\mathbf{x}}) + {\mathbf{F}}_{weight}({\mathbf{x}}) +
   {\mathbf{F}}_{turbine}({\mathbf{x}}) = 0

for the six motions :math:`{\mathbf{x}}` of the platform and for every load case. It is found with Newton's method. MoorPy
computes the forces of the mooring lines at the displaced position, so that their nonlinear stiffness is
included. The centers of mass and of buoyancy and the tower base turn with the platform, and the buoyancy changes with the
rise and tilt of the waterplane. The equations hold for large offsets and for angles at which the waterplane keeps its shape.
The loads of the turbine keep their global directions, and include the wind on the tower.

Current, the mean drift force of the waves, and the wind on the platform are not included, because *FloatingSE* only computes the
largest wave loads. For large semisubmersibles in strong currents they add several meters of offset.

The results are used in two constraints. The largest horizontal offset of all load cases, relative to the allowed one (``max_surge``
times the water depth), and the largest angle of heel relative to the operational heel, both have to be below one,

.. math::

   \frac{\max \sqrt{x_1^2 + x_2^2}}{f_{surge} D} \leq 1;\qquad
   \frac{\max \sqrt{x_4^2 + x_5^2}}{\varphi_{operation}} \leq 1

The first one also makes sure that the loads of lines and anchors, which are those at the allowed offset, cover the load cases of the turbine.
A warning is printed if the equilibrium is not stable. The angle of heel has no meaning then, and
the metacentric height has to be a constraint.

Metacentric Height
~~~~~~~~~~~~~~~~~~

.. _fig_metaA:
.. figure::  /images/floatingse/metacenterA.*
    :height: 500px
    :align: center

    Static stability of floating offshore wind turbine in neutral position.


.. _fig_metaB:
.. figure::  /images/floatingse/metacenterB.*
    :height: 500px
    :align: center

    Static stability of floating offshore wind turbine in pitched position.


The restoring moment of the platform itself comes from the motion of the
center of buoyancy away from alignment with the center of mass. This is
a standard calculation in naval architecture :cite:`thiagarajan2014` and is diagrammed in Figure
[fig:metacenter]. In this diagram, the center of mass is denoted,
:math:`G`, the center of buoyancy is :math:`B`, and the metacenter is
:math:`M`. In neutral conditions (Figure [fig:metacenter]a), all of
these points are vertically aligned.

As the structure lists or heels, the center of buoyancy shifts toward
the side of the structure that is more submerged (from :math:`B` to
:math:`B'`) and the buoyancy force no longer passes through the center
of mass. Instead, the buoyancy force passes through the metacenter with
an effective moment arm of :math:`GZ` from the center of mass (Figure
[fig:metacenter]b). The metacenter is defined as the common point
through which the buoyancy force acts as it pitches through small
displacements, for bodies with sufficient freeboard margin.

The metacenteric height, :math:`GM` is most easily calculated as an
offset from the center of buoyancy (:math:`BM`) by,

.. math:: h_{meta} = M - G = GM = BM + BG;\quad BM = \frac{I_w}{V}

where :math:`BG`, the distance between the centers of buoyancy and
gravity is easily calculated, :math:`I_w` is the second moment of area
of the substructure waterplane (with units of ) and :math:`V` is the
total volume of displacement (with units of ). Note that for
semisubmersible type geometries, :math:`I_w` is calculated with the
parallel axis theorem for all of the columns at the waterplane,

.. math:: I_w = \sum_i \left( I_{w,i} + S_ir_i^2 \right)

where :math:`S_i` is the waterplane cross sectional area of the
:math:`i`-th column and :math:`r_i` is the distance from the waterplane
centroid to the :math:`i`-th column centroid.

The restoring moment is then the buoyancy force acting through the
restoring arm, :math:`GZ`,

.. math:: M_{meta} = F_B GZ = F_B GM \sin \varphi

where :math:`\varphi` is the angle of heel.

For this reason, the metacenter must be located above the center of mass
for static stability without mooring lines. The metacentric heights in roll and pitch are
available as constraints. They do not apply to tension leg platforms, which are stable because of their tendons.

.. _hydrodynamic-label:

Hydrodynamic Stability
----------------------

Floating bodies are typically modeled, for small motions and linearized
behavior, as a second-order differential system with mass, damping, and
spring stiffness terms,

.. math::

   \left({\mathbf{M}} + {\mathbf{A}}\right)\ddot{{\mathbf{x}}} + {\mathbf{C}}\dot{{\mathbf{x}}} +
     {\mathbf{K}} = {\mathbf{F}}\left( t \right)

where :math:`{\mathbf{x}}\in{\mathbb{R}}^6` is the six-degree of freedom
vector (commonly ordered as 1-surge, 2-sway, 3-heave, 4-roll, 5-pitch,
6-yaw), :math:`{\mathbf{M}}` is the mass matrix, :math:`{\mathbf{A}}` is
the added mass matrix, :math:`{\mathbf{C}}` is the damping matrix, and
:math:`{\mathbf{K}}` is the stiffness matrix. The right-hand side of the
equation captures the time-dependent summation of all forces.

As a low-fidelity, quasi-static sizing and cost module, *FloatingSE*
does not attempt to capture all of the matrix entries or forcing terms
of the hydrodynamics, in particular no damping and no response to waves. WEIS can use the frequency-domain
solver RAFT for that. *FloatingSE* does compute the mass, added mass and stiffness matrices, and
the natural frequencies of the rigid motions from the eigenvalue problem of all six motions,

.. math::

   \left[ {\mathbf{K}} - \omega_i^2 \left({\mathbf{M}} + {\mathbf{A}}\right) \right] {\mathbf{v}}_i = 0

The coupling between the motions matters: the period of pitch of a semisubmersible is the one
of a rotation about a point far from the origin. Every mode is named after the
motion with the largest share of its kinetic energy. All matrices are for motions of the origin on the
water surface, at the position without loads of the turbine.

The added mass matrix comes from strip theory. Each slice of a submerged member with the cross-sectional area :math:`S` adds the mass

.. math::

   d{\mathbf{A}} = \rho C_a S \left({\mathbf{I}} - {\mathbf{t}}{\mathbf{t}}^T\right) ds

for translations across its axis :math:`{\mathbf{t}}`, which is then moved to the origin for all six motions. The coefficient :math:`C_a` is the one of the
windIO file, or 1 for circular members without a value, and depends on the aspect ratio for rectangular ones. The end faces of a member, except those inside of other
members or above the water, and changes of the diameter add a mass along the axis of 0.6 times the water in a half sphere on the face. The
added mass does not depend on the frequency. For large columns close to each other, and for the yaw of a spar, the
results of a potential flow solver are more accurate.

The stiffness matrix is the sum of the contributions of the mooring lines, buoyancy and weight,

.. math::

   {\mathbf{K}} = {\mathbf{K}}^{moor} + {\mathbf{K}}^{hydro} + {\mathbf{K}}^{weight};\quad K_{33}^{hydro} = \rho g
     S_{w};\quad K_{55}^{hydro} = \rho g \left( \int x^2 dS_w + V z_{cb} \right);\quad K_{55}^{weight} = - m_{sys}\, g\, z_{cg}

where :math:`S_w` is the waterplane area, and with the corresponding terms for roll and for the coupling of heave, roll and pitch. The
stiffness of the mooring lines is the derivative of their forces, from MoorPy.

For platforms similar to OC3, VolturnUS-S and the IEA 22 MW semisubmersible, the periods agree within about 2% with those of RAFT, if RAFT is
evaluated without loads as well. RAFT, as called by WEIS, reports the periods at the position of
the last load case, where the stiffness of the mooring lines is different.

Once the rigid body natural frequencies (eigenmodes) of the system are
calculated, they are compared against the standard wave frequencies
range, and expressed as a design constraint (with a partial safety
factor).



References
----------

.. bibliography:: ../../references.bib
   :filter: docname in docnames
