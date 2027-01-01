.. _precomp:

-------------------------------
PreComp
-------------------------------

PreComp :cite:`Bir2005` implements a modified classic laminate theory combined with a shear-flow approach to estimate equivalent sectional inertial and stiffness properties of slender and hollow composite structures. PreComp requires the geometric description of the blade (chord, twist, section profile shapes, web locations), along with the internal structural layup (laminate schedule, orientation of fibers, laminate material properties). It allows for high-flexibility in the specification of the composite layup both spanwise and chordwise.

PreComp offers the attractive advantages of running almost instantaneously and not requiring sophisticated meshing routines. However, PreComp suffers the limitation that it does not estimate the shear stiffness terms. In addition, the other stiffness and inertia terms suffer inaccuracies compared to three dimensional finite element models :cite:`precompvs3D`.

Users interested to know more about PreComp should refer to the PreComp User Guide, which is available here `https://www.nrel.gov/docs/fy06osti/38929.pdf <https://www.nrel.gov/docs/fy06osti/38929.pdf>`_.

Precomp should be handled as a preliminary/conceptual design tool. Users interested in a more accurate tool should consider using the framework SONATA, which is an Python-based open source framework that has the ability to call the commercial solver VABS and the open source solver ANBA4 :cite:`FEIL2020112755`.

Code
====

PreComp was originally written in Fortran. WISDEM uses a version in Python with the same equations, which needs no Fortran compiler. The section properties are computed in the file ``wisdem/precomp/properties.py`` and their derivatives in ``wisdem/precomp/section_derivatives.py``, while ``wisdem/precomp/precomp.py`` describes the sections of a blade. The original source code is kept for reference in ``wisdem/precomp/src/PreCompPy.f90``.

PreComp places the shear center at the center of the axial stiffness of the shell, and computes the torsional stiffness for the shell as a single cell without its webs. Compared with the published properties of the IEA 3.4 and 15 MW blades, this shear center is up to half a meter too close to the trailing edge, and the torsional stiffness up to 60% too low in the outer half of the blade. The other stiffnesses mostly agree within about 15%.

These two only matter for the twist of the blade, so that PreComp's values stay as they are by default. With the option ``aeroelastic_deflection`` or ``aeroelastic_performance`` of RotorSE, ``wisdem/precomp/shear_flow.py`` computes both from the shear flow in all cells of the section (outputs ``GJ_cells``, ``x_shear`` and ``y_shear``), and the 6x6 stiffness matrices contain them. This torsional stiffness is within 18% of the published one except at the tip of the 3.4 MW blade, and the shear center within 0.1 m over most of the span. The torsional frequencies still use PreComp's stiffness.

The OpenMDAO component ``RunPreComp`` in the file ``wisdem/rotorse/rotor_elasticity.py`` runs PreComp for all sections of the blade.


Bibliography
============

.. bibliography:: ../../references.bib
   :filter: docname in docnames
