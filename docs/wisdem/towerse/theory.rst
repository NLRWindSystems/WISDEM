.. _theory:

Theory
------

The tower class can be used to model a wind turbine tower or a tower/monopile configuration.
No distinction is made between the tower and foundation, and so the term tower will be used throughout to refer to the entire structure.
The current implementation assumes that the tower has cylindrical shell sections.
The underlying analysis has the capability to handle general sections should such be desired.
Dynamics for floating turbines are not included in TowerSE, but are instead included within WISDEM's floating module, FloatingSE.

Theory for the finite element code is available at the website: `gradframe <https://github.com/gbarter/gradframe>`_.
The RNA (rotor/nacelle/assembly) affects the stiffness of the structure and top loads.
It is assumed that the RNA is a rigid body with respect to the tower modes.
The RNA mass properties are transferred to the tower top using the generalized parallel axis theorem.
Two different buckling approaches are implemented.
A shell buckling method from Eurocode :cite:`Eurocode` and a global buckling method from Germanischer Lloyd :cite:`GL2005`.
The implementation of the Eurocode buckling is modified slightly so as to produce continuously differentiable output.
Since the tower is typically reinforced at shorter distances than the full tower length, the user may specify the reinforcement length.
Hoop stress is estimated using the Eurocode method.
Axial and shear stress calculations are done for cylindrical shell sections and are combined with hoop stress into a von Mises stress.
Fatigue uses supplied damage equivalent moments, which are converted to stress for the given geometry.
Using the stress, and inputs for the number of cycles and slope of the S-N curve allows for a damage calculation.

Computation of drag loads is done assuming drag over a smooth circular cylinder as a function of Reynolds number :cite:`Roshko`.
With a geometry yaml file, the tower uses the drag coefficients of the file (``cd`` in the ``outer_shape`` of the tower) instead.  Negative values select the coefficients that depend on the Reynolds number.
Wave drag loads are computed using Morrison's equation.
Morrison's equation predicts the hydrodynamic loads on a cylinder with three terms.
These terms correspond to a drag force and the inertial forces due to wave motion and cylinder motion.
The current analysis neglects the motion of the tower.
With that assumption the two remaining forces per unit length are given as

.. math:: {{F_i}^\prime_{max}} = \frac{\pi}{4} \rho_{water} A_{current} c_m d^2

.. math:: {{F_d}^\prime_{max}} = \frac{1}{2} \rho_{water} U_{current}^2 c_d  d

The inertia coefficient is :math:`c_m = 1 + c_a`.  The added mass coefficient :math:`c_a` (``ca_usr``) is 1 by default, so that :math:`c_m = 2`.  The diffraction of waves by monopiles with a large diameter relative to the wave length, which reduces :math:`c_m`, is not included.

The calculation of the resulting drag is separated from the actual velocity distributions, which are handled in the commonse.environment module.
The environment model provides default implementations for power-law wind profiles, logarithmic-law wind profiles, and linear wave theory.
The stiffness of the soil around a monopile is described in the next section.

.. _monopile_soil:

Soil Around a Monopile
^^^^^^^^^^^^^^^^^^^^^^

By default the monopile is clamped: all nodes from the tip of the pile to the sea floor are fixed.
With the option :code:`soil_springs` the pile can bend in the soil, which lowers the natural frequencies and moves the largest bending moment below the sea floor.

**Lateral springs.**
The soil is a Winkler foundation, a bed of independent springs along the embedded pile.
At the depth :math:`z` below the sea floor, a sideways displacement :math:`u` of the pile gives a force per length of pile of :math:`k(z)\,u`, with

.. math:: k(z) = c \, E_s \left(\frac{z}{D}\right)^n, \qquad E_s = 2 G \left(1 + \nu\right)

where :math:`D` is the diameter of the pile, :math:`G` and :math:`\nu` are the shear modulus and Poisson's ratio of the soil, and :math:`c` is a factor without units.
The bending of the pile then follows

.. math:: \frac{d^2}{dz^2}\left(EI \frac{d^2 u}{dz^2}\right) + k(z)\, u = 0

to which the model adds the shear flexibility of the pile, its mass, and the effect of the axial force if :code:`geom` is on.
The exponent :math:`n` depends on the soil profile:

===================  ===============  ==========================================================
Profile              :math:`n`        Stiffness
===================  ===============  ==========================================================
:code:`uniform`      0                the same at all depths
:code:`parabolic`    0.5              grows with the square root of the depth
:code:`linear`       1                proportional to the depth
===================  ===============  ==========================================================

For the last two, :math:`G` is the shear modulus at a depth of one pile diameter.

**The factor.**
The default is :math:`c = 2`.
It was chosen so that the head of the pile has a flexibility similar to that in the formulas of Shadlou and Bhattacharya for monopiles :cite:`Shadlou2016`, with the coefficients as given by Yu and Amdahl :cite:`Yu2023`.
The comparison for uniform soil used piles with diameters of 4 to 11 m and embedded lengths of 30 to 45 m, soils with :math:`E_s` from 20 to 390 MPa, and a horizontal force 80 m above the sea floor, without the shear flexibility of the pile.
With :math:`c = 2` the flexibility was between 0.8 and 1.3 times that of the formulas in most cases, and up to twice as large for short piles in soft soil.
For the two profiles that grow with depth, a pile with a diameter of 8 m was 1.3 times as flexible for lengths of 45 to 70 m, and 1.6 to 1.7 times for a length of 30 m.
The value of :math:`c` that matches the formulas exactly depends on the pile and the soil, and was between 1 and 5.
If the stiffness of the foundation matters for a design, choose :math:`c` to match a geotechnical analysis of the site.

**Vertical and torsional springs.**
These act once, at the tip of the pile, and represent the soil along the whole embedded length :math:`h` :cite:`Arya1979`:

.. math:: k_z = \frac{4 G r}{1 - \nu} \left(1 + 0.6 \left(1 - \nu\right)\frac{h}{r}\right), \qquad k_\phi = \frac{16}{3} G r^3

with the radius of the pile :math:`r`.

**In the beam elements.**
The springs act along the whole length of the elements, not only at the nodes.
In each element the stiffness is a straight line with the mean and the first moment of :math:`k(z)` over the element.
Results therefore depend little on the number of elements: for the IEA 10, 15 and 22 MW turbines, the first natural frequency with the default of three elements in the soil was within 0.3% of a model with 60 elements.

**Limits.**

- The springs are linear. They describe small motions, and there are no p-y curves, so there is no softening of the soil at large loads and no check of the capacity of the soil.
- The profile applies to one kind of soil. Layers are not available.
- Mass and damping of the soil, scour, and cyclic degradation are not included.
- The springs do not resist the rotation of the pile and there are no separate springs for shear at the tip, which matter most for short piles with a large diameter.

**Changes from earlier versions.**
Before, the soil was represented by springs for the stiffness of the whole foundation, but these were applied at every node of the embedded pile.
The stiffness therefore grew with the number of nodes, and natural frequencies with it.
The present model does not have this error. Natural frequencies are lower than before in the cases compared: by about 2% for the IEA 15 and 22 MW turbines.

Mode Shapes of a Tower on a Monopile or Jacket
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If the model has a monopile or a jacket, and a tower, natural frequencies and mode shapes come from both together, with the boundary conditions of the monopile or with the feet of the jacket fixed, so the base of the tower moves and rotates.
The frequency constraints of the tower use these frequencies too.  For a floating turbine they use the frequencies of the tower on the platform, and for a land-based turbine those of a tower with a fixed base.
For the polynomials of the tower, the displacement and the rotation of its base are removed first, because the polynomials of ElastoDyn start at :math:`x^2` and describe a shape without displacement and slope at the base.

.. bibliography:: ../../references.bib
   :filter: docname in docnames
